"""Cold-start fund holdout and per-user train/val/test split (owner: Guanglei).

Implemented to the three decisions Guanglei posted on 21 Oct, so that the official split
exists and the evaluation can run. If his own implementation lands, that one wins: this is
the same interface and the same stated rules, not a competing design.

- **floor**, with at least one held-out interaction in each of val and test. His measurement:
  users keep 6.8 training interactions on average under floor against 5.9 under round, and
  the hybrid's user-side switch at `min_interactions = 5` fires for 3% of users under floor
  against 20% under round. With 8-15 interactions per user that choice is not cosmetic.
- **cold funds stratified** by `fund_risk` and popularity tercile. The 22 index funds carry
  26% of all interactions, so a uniform draw can land on a few of them and swing every
  cold-start number.
- **seed 42**, the same one `data_v1` was generated with, recorded beside every result.
"""
import numpy as np

SEED = 42


def make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=None):
    """Choose ~n_cold funds with no training interactions.

    R: (n_users, n_funds) float32.
    Returns cold_flags: (n_funds,) bool, True for cold-start funds.

    Stratified rather than uniform. Funds are bucketed by popularity tercile and, when
    `fund_risk` is given, by risk level as well; the quota is spread across buckets in
    proportion to their size. A uniform draw would be unbiased in expectation and still
    wrong in any single draw, because one bucket here holds a quarter of the interactions.
    """
    rng = np.random.default_rng(seed)
    pop = (R > 0).sum(axis=0)
    n_funds = len(pop)

    # Popularity terciles over funds that have any interaction at all.
    live = pop > 0
    edges = np.quantile(pop[live], [1 / 3, 2 / 3])
    strat = np.digitize(pop, edges)                       # 0, 1, 2
    if fund_risk is not None:
        strat = strat * 10 + np.asarray(fund_risk)        # risk x popularity cells

    cold = np.zeros(n_funds, dtype=bool)
    cells = [np.flatnonzero(live & (strat == c)) for c in np.unique(strat[live])]
    sizes = np.array([len(c) for c in cells], dtype=float)
    # Largest-remainder apportionment, so the quota is met exactly rather than approximately.
    exact = n_cold * sizes / sizes.sum()
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - take))[: n_cold - take.sum()]:
        take[i] += 1
    for cell, t in zip(cells, take):
        if t:
            cold[rng.choice(cell, size=min(t, len(cell)), replace=False)] = True
    return cold


def split_per_user(R, cold_flags, val_frac=0.2, test_frac=0.2, seed=SEED):
    """Per-user holdout of interactions.

    Cold-start funds' interactions are removed from R_train (they go to val/test only).
    Returns R_train, R_val, R_test: each (n_users, n_funds) float32.

    Sizes use floor, then every user who has the material to spare is guaranteed at least
    one held-out interaction in each of val and test. Without that guarantee a user with 8
    interactions contributes to the training signal and to nothing else, and recall is then
    averaged over a silently smaller population than the sample size suggests.

    Cold funds are assigned first, split between val and test, so the cold-start metric has
    something to measure on both sides.
    """
    rng = np.random.default_rng(seed)
    R = np.asarray(R, dtype=np.float32)
    cold = np.asarray(cold_flags, dtype=bool)
    tr, va, te = R.copy(), np.zeros_like(R), np.zeros_like(R)

    for u in range(R.shape[0]):
        items = np.flatnonzero(R[u] > 0)
        if len(items) == 0:
            continue
        rng.shuffle(items)
        is_cold = cold[items]
        cold_items, warm_items = items[is_cold], items[~is_cold]

        # Cold interactions never stay in train; alternate them between val and test.
        for j, it in enumerate(cold_items):
            (va if j % 2 == 0 else te)[u, it] = R[u, it]
            tr[u, it] = 0.0

        n = len(warm_items)
        n_val, n_test = int(np.floor(val_frac * n)), int(np.floor(test_frac * n))
        # Guarantee one each, but never at the cost of emptying training.
        if n - n_val - n_test >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for it in warm_items[:n_val]:
            va[u, it] = R[u, it]
            tr[u, it] = 0.0
        for it in warm_items[n_val:n_val + n_test]:
            te[u, it] = R[u, it]
            tr[u, it] = 0.0
    return tr, va, te


def validate_splits(R, R_train, R_val, R_test, cold_flags):
    """Return a dict of checks. Every value must be True before the split is used."""
    tr, va, te = R_train > 0, R_val > 0, R_test > 0
    cold = np.asarray(cold_flags, dtype=bool)
    return {
        "shapes match": R_train.shape == R_val.shape == R_test.shape == R.shape,
        "partition is exact": int((tr | va | te).sum()) == int((R > 0).sum()),
        "train and val disjoint": not (tr & va).any(),
        "train and test disjoint": not (tr & te).any(),
        "val and test disjoint": not (va & te).any(),
        "no cold fund in train": int(tr[:, cold].sum()) == 0,
        "every user keeps training signal": bool((tr.sum(axis=1) > 0).all()),
        "cold funds present in val or test": bool((va | te)[:, cold].any()),
    }
