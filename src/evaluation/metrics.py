"""Ranking and beyond-accuracy metrics (owner: Jiahe).

All take top-K recommendations as (n_users, K) int arrays and held-out relevance as (n_users, n_funds).

Relevance on implicit data is `R_heldout > 0`: a held-out interaction is the positive.
Every function accepts either the raw float32 held-out matrix or an already-boolean mask, so
callers do not have to remember which one they are holding.

Two functions return `(value, n_users_counted)` rather than a bare float — recall and
cold-fund recall both have a per-user denominator that can be zero, and users with an empty
denominator are dropped from the mean rather than counted as zero. Report that count beside
the metric: a recall averaged over 90 users is not the same claim as one averaged over 2,000.

**Empty slots are -1.** Once the suitability filter is on, a user can have fewer than k
eligible funds, and the list has to be able to say so. `src/engines/suitability.top_k` uses
-1 for that and this module follows it, so the two are interchangeable.

The convention has to be honoured explicitly in every function, because numpy will not
complain: `rel[rows, -1]` is the *last* fund, not a missing one, so an unguarded index turns
every empty slot into a lookup against an arbitrary fund. Measured on a one-user example,
that reads Precision@2 as 1.0000 where the answer is 0.5000. Nothing raises. Hence `_slots()`
below, and hence the test for it.
"""
import numpy as np


def _rel(R_heldout):
    """Boolean relevance mask. Accepts a float interaction matrix or a bool mask."""
    if R_heldout.dtype == bool:
        return R_heldout
    return R_heldout > 0


def _slots(topk):
    """(filled, safe) for a top-k array that may contain -1 padding.

    `filled` marks real recommendations; `safe` is indexable without wrapping. Index with
    `safe`, then zero out wherever `filled` is False.
    """
    filled = topk >= 0
    return filled, np.where(filled, topk, 0)


def top_k(scores, R_train, k=10, mask_seen=True, allowed=None):
    """Rank funds per user and return the top k as a (n_users, k) int array.

    Not a metric, but every metric below depends on it, so it lives here and everyone uses
    the same one.

    mask_seen  drops funds the user already interacted with in training. On, by default:
               recommending something already held is not a recommendation.
    allowed    optional bool mask, either (n_funds,) or (n_users, n_funds). This is where
               the suitability filter plugs in — pass risk-compatible funds only.

    Masking is done with -inf rather than 0 on purpose. Scores from an adjusted-cosine
    engine go negative, so zeroing a masked fund would float it above genuinely disliked
    ones. The same applies to anything the engine could not score: send -inf, not 0.
    """
    s = np.asarray(scores, dtype=np.float64).copy()
    if mask_seen:
        s[R_train > 0] = -np.inf
    if allowed is not None:
        a = np.asarray(allowed)
        s[~(a if a.ndim == 2 else np.broadcast_to(a, s.shape))] = -np.inf
    # argpartition is O(n) where a full sort is O(n log n); at 10,000 x 600 x 5 configs
    # x sweeps that difference is the run finishing inside a Colab session or not.
    part = np.argpartition(-s, kth=k - 1, axis=1)[:, :k]
    row = np.arange(s.shape[0])[:, None]
    order = np.argsort(-s[row, part], axis=1, kind="stable")
    out = part[row, order]
    # A slot whose score is still -inf had no eligible fund to put there. Say so with -1
    # rather than returning a masked fund as though it had been recommended.
    return np.where(np.isfinite(s[row, out]), out, -1)


def precision_at_k(topk, R_heldout, k=10):
    """Share of the top k that is relevant, averaged over users.

    Low precision alone does not say why. Read it against coverage and novelty: low
    precision with a narrow, repetitive list is over-specialisation; low precision with a
    wide one is a weak signal.
    """
    rel = _rel(R_heldout)
    row = np.arange(topk.shape[0])[:, None]
    filled, safe = _slots(topk[:, :k])
    hits = np.where(filled, rel[row, safe], False)
    # Denominator stays k. An empty slot is a slot the system failed to fill, and shrinking
    # the denominator would reward a filter for having nothing to say.
    return float(hits.sum(axis=1).mean() / k)


def recall_at_k(topk, R_heldout, k=10):
    """Share of a user's held-out funds that the top k caught.

    Returns (value, n_users_counted). Users with no held-out interaction are excluded —
    their denominator is zero and they cannot be judged either way.
    """
    rel = _rel(R_heldout)
    row = np.arange(topk.shape[0])[:, None]
    filled, safe = _slots(topk[:, :k])
    hits = np.where(filled, rel[row, safe], False).sum(axis=1)
    n_rel = rel.sum(axis=1)
    valid = n_rel > 0
    if not valid.any():
        return 0.0, 0
    return float((hits[valid] / n_rel[valid]).mean()), int(valid.sum())


def ndcg_at_k(topk, R_heldout, k=10):
    """Normalised discounted cumulative gain.

    What it adds over precision is position. A hit at rank 1 and a hit at rank 10 score the
    same under precision and differently here. Binary relevance, so
    DCG = sum(hit_i / log2(i+1)) counting i from 1, and IDCG is the DCG you would get with
    every relevant fund (up to k) packed at the top.
    """
    rel = _rel(R_heldout)
    row = np.arange(topk.shape[0])[:, None]
    filled, safe = _slots(topk[:, :k])
    hits = np.where(filled, rel[row, safe], False).astype(float)
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discount).sum(axis=1)

    n_rel = np.minimum(rel.sum(axis=1), k).astype(int)
    # IDCG depends only on how many relevant funds a user has, so precompute the prefix
    # sums once and look up, instead of building an ideal ranking per user.
    ideal = np.concatenate([[0.0], np.cumsum(discount)])
    idcg = ideal[n_rel]

    valid = idcg > 0
    if not valid.any():
        return 0.0
    return float((dcg[valid] / idcg[valid]).mean())


def catalog_coverage(topk, n_funds):
    """Share of the catalogue that appears in anyone's list.

    The most direct reading of popularity bias there is. A system that reaches 5% of the
    catalogue is recommending the same handful of funds to everybody, whatever its
    precision says.
    """
    return float(len(np.unique(topk[topk >= 0])) / n_funds)


def novelty(topk, R_train):
    """Mean item self-information, -log2(popularity).

    Popularity is the share of training users who interacted with the fund. Rarer fund,
    larger self-information, so higher means the lists reach further down the tail. Funds
    absent from training would give log(0), so popularity is floored at 1/n_users — the
    same as assuming one person touched it.
    """
    n_users = R_train.shape[0]
    pop = (R_train > 0).sum(axis=0) / n_users
    pop = np.maximum(pop, 1.0 / n_users)
    filled, safe = _slots(topk)
    if not filled.any():
        return 0.0
    # Averaged over filled slots only: an empty slot has no fund and therefore no popularity.
    return float((-np.log2(pop))[safe][filled].mean())


def cold_fund_recall(topk, R_heldout, cold_flags, k=10):
    """Recall restricted to cold-start funds.

    CF cannot score a fund with no training interactions, so this is the metric that
    measures what the hybrid buys over pure CF. Denominator is a user's held-out
    interactions that fall on cold funds.

    Returns (value, n_users_counted). Check that count before quoting the number: if only
    a handful of users have a cold fund in their test set, the metric has no resolution
    and should be reported as not measurable rather than as a result.
    """
    rel = _rel(R_heldout)
    row = np.arange(topk.shape[0])[:, None]
    filled, safe = _slots(topk[:, :k])
    hit_cold = np.where(filled, rel[row, safe] & cold_flags[safe], False)
    n_cold_rel = (rel & cold_flags[None, :]).sum(axis=1)
    valid = n_cold_rel > 0
    if not valid.any():
        return 0.0, 0
    return float((hit_cold.sum(axis=1)[valid] / n_cold_rel[valid]).mean()), int(valid.sum())


def intra_list_diversity(topk, F):
    """ILD = 1 - mean pairwise cosine similarity inside each list, averaged over users.

    Not on the required list; included because it separates two things coverage cannot.
    Coverage is a property of all the lists together, ILD is a property of one list. A
    system can reach a wide slice of the catalogue while still handing each individual
    user ten near-identical funds, and only ILD shows that.

    F is the fund feature matrix, not a score matrix.
    """
    norms = np.linalg.norm(F, axis=1, keepdims=True)
    unit = F / np.where(norms > 0, norms, 1.0)
    k = topk.shape[1]
    if k < 2:
        return 0.0
    vals = []
    for u in range(topk.shape[0]):
        sel = topk[u][topk[u] >= 0]
        # Diversity of a list of one is undefined, not zero. Those users are dropped.
        if len(sel) < 2:
            continue
        v = unit[sel]
        iu = np.triu_indices(len(sel), k=1)
        vals.append(1.0 - (v @ v.T)[iu].mean())
    if not vals:
        return 0.0
    return float(np.mean(vals))
