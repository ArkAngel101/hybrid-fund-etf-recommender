"""Official split utilities for the AAI6650 hybrid fund/ETF recommender.

Owner: Guanglei Han

Final team decisions from the 2026-10-21 Teams discussion:
- shared dataset: data_v1
- shared random seed: 42
- per-user warm holdout rounding: floor
- validation/test holdouts remain represented when feasible
- 60 cold-start funds
- cold funds selected with fund_risk x popularity-tercile stratification
- popularity is the number of users interacting with a fund
- cold funds must never appear in R_train
"""

import numpy as np

# Shared project seed; exported for Jiahe's evaluation runner.
SEED = 42


def _validate_R(R):
    R = np.asarray(R)
    if R.ndim != 2:
        raise ValueError(f"R must be 2-D (users x funds); got {R.shape}.")
    if R.shape[0] == 0 or R.shape[1] == 0:
        raise ValueError("R must contain at least one user and one fund.")
    if not np.issubdtype(R.dtype, np.number):
        raise TypeError("R must contain numeric interaction values.")
    if not np.all(np.isfinite(R)):
        raise ValueError("R contains NaN or infinite values.")
    return R


def popularity_user_count(R):
    """Return the agreed Config-A popularity statistic: users per fund."""
    R = _validate_R(R)
    return np.count_nonzero(R, axis=0)


def _popularity_terciles(R, active_funds):
    """Assign active funds to rank-based low/mid/high popularity terciles."""
    popularity = popularity_user_count(R)[active_funds]
    order = np.argsort(popularity, kind="stable")
    labels = np.empty(active_funds.size, dtype=np.int8)
    n = active_funds.size
    for rank, position in enumerate(order):
        labels[position] = min(2, (3 * rank) // n)
    return labels, popularity


def _allocate_proportionally(group_sizes, total):
    """Largest-remainder proportional allocation with capacity constraints."""
    sizes = np.asarray(group_sizes, dtype=int)
    if total < 0 or total > int(sizes.sum()):
        raise ValueError("Invalid allocation request.")
    if total == 0:
        return np.zeros_like(sizes)

    raw = sizes / sizes.sum() * total
    allocation = np.floor(raw).astype(int)
    allocation = np.minimum(allocation, sizes)
    remaining = int(total - allocation.sum())

    remainders = raw - np.floor(raw)
    order = np.lexsort((-sizes, -remainders))

    for idx in order:
        if remaining == 0:
            break
        if allocation[idx] < sizes[idx]:
            allocation[idx] += 1
            remaining -= 1

    if remaining:
        for idx in np.argsort(-sizes):
            while remaining and allocation[idx] < sizes[idx]:
                allocation[idx] += 1
                remaining -= 1

    if remaining:
        raise RuntimeError("Unable to allocate the requested cold funds.")
    return allocation


def make_cold_flags(
    R,
    n_cold=60,
    seed=SEED,
    fund_risk=None,
    stratify=True,
):
    """Choose cold-start funds.

    When stratify=True, the 60 funds are sampled proportionally from the
    combined fund_risk x popularity-tercile strata. Only funds with at least
    one observed interaction are eligible.
    """
    R = _validate_R(R)
    if not isinstance(n_cold, (int, np.integer)):
        raise TypeError("n_cold must be an integer.")
    if n_cold < 0:
        raise ValueError("n_cold must be >= 0.")

    active_funds = np.flatnonzero(np.any(R != 0, axis=0))
    if n_cold > active_funds.size:
        raise ValueError(
            f"Requested {n_cold} cold funds but only "
            f"{active_funds.size} funds are active."
        )

    cold_flags = np.zeros(R.shape[1], dtype=bool)
    if n_cold == 0:
        return cold_flags

    rng = np.random.default_rng(seed)

    if not stratify:
        cold_flags[rng.choice(active_funds, n_cold, replace=False)] = True
        return cold_flags

    if fund_risk is None:
        raise ValueError("fund_risk is required for stratified cold selection.")
    fund_risk = np.asarray(fund_risk)
    if fund_risk.shape != (R.shape[1],):
        raise ValueError(
            f"fund_risk must have shape ({R.shape[1]},); "
            f"got {fund_risk.shape}."
        )

    terciles, _ = _popularity_terciles(R, active_funds)
    risks = fund_risk[active_funds]

    keys = [(int(risks[i]), int(terciles[i]))
            for i in range(active_funds.size)]
    unique_keys = sorted(set(keys))
    groups = [
        np.asarray(
            [active_funds[i] for i, key in enumerate(keys)
             if key == group_key],
            dtype=int,
        )
        for group_key in unique_keys
    ]

    allocation = _allocate_proportionally(
        [len(group) for group in groups], n_cold
    )

    selected = []
    for group, take in zip(groups, allocation):
        if take:
            selected.extend(
                rng.choice(group, size=int(take), replace=False).tolist()
            )

    selected = np.asarray(selected, dtype=int)
    if selected.size != n_cold:
        raise AssertionError(
            f"Expected {n_cold} cold funds; got {selected.size}."
        )

    cold_flags[selected] = True
    return cold_flags

    # Popularity terciles over funds that have any interaction at all.
    live = pop > 0
    edges = np.quantile(pop[live], [1 / 3, 2 / 3])
    strat = np.digitize(pop, edges)                       # 0, 1, 2
    if fund_risk is not None:
        strat = strat * 10 + np.asarray(fund_risk)        # risk x popularity cells

def _holdout_counts(n_items, val_frac, test_frac, rounding="floor"):
    """Compute warm-item holdout counts while preserving training history."""
    if n_items <= 1:
        return 0, 0

    if rounding == "floor":
        round_fn = np.floor
    elif rounding == "round":
        round_fn = lambda x: np.floor(x + 0.5)
    else:
        raise ValueError("rounding must be 'floor' or 'round'.")

    n_val = int(round_fn(n_items * val_frac))
    n_test = int(round_fn(n_items * test_frac))

    # With the project range of ~8-15 interactions per user, both sets should
    # normally be present. These guards also keep small toy tests useful.
    if val_frac > 0 and n_val == 0 and n_items >= 3:
        n_val = 1
    if test_frac > 0 and n_test == 0 and n_items >= 3:
        n_test = 1

    # Preserve at least one warm training interaction whenever possible.
    max_holdout = n_items - 1
    while n_val + n_test > max_holdout:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            break

    return n_val, n_test


def split_per_user(
    R,
    cold_flags,
    val_frac=0.20,
    test_frac=0.20,
    seed=SEED,
    rounding="floor",
):
    """Create R_train, R_val and R_test from the shared interaction matrix."""
    R = _validate_R(R)
    cold_flags = np.asarray(cold_flags, dtype=bool)

    if cold_flags.shape != (R.shape[1],):
        raise ValueError(
            f"cold_flags must have shape ({R.shape[1]},); "
            f"got {cold_flags.shape}."
        )

    for name, frac in (("val_frac", val_frac), ("test_frac", test_frac)):
        if not np.isscalar(frac) or not np.isfinite(frac):
            raise TypeError(f"{name} must be finite.")
        if frac < 0 or frac >= 1:
            raise ValueError(f"{name} must be in [0, 1).")
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac must be < 1.")

    R32 = R.astype(np.float32, copy=False)
    R_train = np.zeros_like(R32, dtype=np.float32)
    R_val = np.zeros_like(R32, dtype=np.float32)
    R_test = np.zeros_like(R32, dtype=np.float32)

    rng = np.random.default_rng(seed)

    for user_idx in range(R32.shape[0]):
        interacted = np.flatnonzero(R32[user_idx] != 0)
        if interacted.size == 0:
            continue

        cold_idx = interacted[cold_flags[interacted]].copy()
        warm_idx = interacted[~cold_flags[interacted]].copy()

        if warm_idx.size:
            rng.shuffle(warm_idx)
            n_val, n_test = _holdout_counts(
                warm_idx.size, val_frac, test_frac, rounding
            )

            test_idx = warm_idx[:n_test]
            val_idx = warm_idx[n_test:n_test + n_val]
            train_idx = warm_idx[n_test + n_val:]

            R_train[user_idx, train_idx] = R32[user_idx, train_idx]
            R_val[user_idx, val_idx] = R32[user_idx, val_idx]
            R_test[user_idx, test_idx] = R32[user_idx, test_idx]

        # Cold funds are deliberately invisible in training.
        if cold_idx.size:
            rng.shuffle(cold_idx)
            n_cold_val = cold_idx.size // 2
            if cold_idx.size % 2 == 1 and rng.random() < 0.5:
                n_cold_val += 1

            cold_val_idx = cold_idx[:n_cold_val]
            cold_test_idx = cold_idx[n_cold_val:]
            R_val[user_idx, cold_val_idx] = R32[user_idx, cold_val_idx]
            R_test[user_idx, cold_test_idx] = R32[user_idx, cold_test_idx]

    return R_train, R_val, R_test


def validate_splits(R, R_train, R_val, R_test, cold_flags):
    """Return named validation checks for the split contract.

    The dictionary interface is consumed directly by Jiahe's
    ``scripts/run_experiments.py``. Every value must be ``True`` before the
    split is used for tuning or final evaluation.
    """
    R = _validate_R(R).astype(np.float32, copy=False)
    R_train = np.asarray(R_train)
    R_val = np.asarray(R_val)
    R_test = np.asarray(R_test)
    cold_flags = np.asarray(cold_flags)

    shapes_match = (
        R_train.shape == R_val.shape == R_test.shape == R.shape
        and cold_flags.shape == (R.shape[1],)
    )
    dtypes_match = (
        R_train.dtype == np.float32
        and R_val.dtype == np.float32
        and R_test.dtype == np.float32
        and cold_flags.dtype == bool
    )

    if not shapes_match:
        return {
            "shapes match": False,
            "dtypes match contract": dtypes_match,
            "partition is exact": False,
            "train and val disjoint": False,
            "train and test disjoint": False,
            "val and test disjoint": False,
            "no cold fund in train": False,
            "every user keeps training signal": False,
            "cold funds present in val or test": False,
        }

    tr = R_train != 0
    va = R_val != 0
    te = R_test != 0
    cold = cold_flags.astype(bool, copy=False)

    return {
        "shapes match": True,
        "dtypes match contract": dtypes_match,
        "partition is exact": bool(np.array_equal(R_train + R_val + R_test, R)),
        "train and val disjoint": bool(not np.any(tr & va)),
        "train and test disjoint": bool(not np.any(tr & te)),
        "val and test disjoint": bool(not np.any(va & te)),
        "no cold fund in train": bool(not np.any(R_train[:, cold] != 0)),
        "every user keeps training signal": bool(np.all(np.count_nonzero(R_train, axis=1) > 0)),
        "cold funds present in val or test": bool(np.any((va | te)[:, cold])),
    }

def summarize_splits(
    R,
    R_train,
    R_val,
    R_test,
    cold_flags,
    thresholds=range(3, 10),
):
    """Return report-ready split diagnostics."""
    R = np.asarray(R)
    R_train = np.asarray(R_train)
    R_val = np.asarray(R_val)
    R_test = np.asarray(R_test)
    cold_flags = np.asarray(cold_flags, dtype=bool)

    total = int(np.count_nonzero(R))
    train_n = int(np.count_nonzero(R_train))
    val_n = int(np.count_nonzero(R_val))
    test_n = int(np.count_nonzero(R_test))
    per_user_train = np.count_nonzero(R_train, axis=1)

    return {
        "shape": list(R.shape),
        "cold_funds": int(cold_flags.sum()),
        "total_interactions": total,
        "train_interactions": train_n,
        "val_interactions": val_n,
        "test_interactions": test_n,
        "train_fraction": train_n / total if total else 0.0,
        "val_fraction": val_n / total if total else 0.0,
        "test_fraction": test_n / total if total else 0.0,
        "avg_train_interactions_per_user": float(per_user_train.mean()),
        "cold_train_interactions": int(
            np.count_nonzero(R_train[:, cold_flags])
        ),
        "cold_val_interactions": int(
            np.count_nonzero(R_val[:, cold_flags])
        ),
        "cold_test_interactions": int(
            np.count_nonzero(R_test[:, cold_flags])
        ),
        "threshold_share": {
            str(int(t)): float(np.mean(per_user_train < t))
            for t in thresholds
        },
    }
