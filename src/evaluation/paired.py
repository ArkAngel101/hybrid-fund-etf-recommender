"""Paired comparisons between configurations scored on the same users (owner: Bijay).

Every configuration is evaluated on the same sample of users, so a difference in a metric should be
tested on per-user differences (a paired bootstrap), not by comparing two unpaired error bars: the
unpaired band ignores that the same user is hard or easy for every configuration at once.
"""
import numpy as np

from .metrics import top_k


def per_user_metrics(scores, R_train, R_heldout, k=10, allowed=None):
    """Per-user Precision@k and NDCG@k, only for users with at least one held-out interaction.

    scores, R_train, R_heldout and allowed are already sliced to the evaluation users.
    Returns (precision, ndcg), each (n_valid_users,).
    """
    tk = top_k(scores, R_train, k=k, allowed=allowed)
    rel = R_heldout > 0
    hit = np.where(tk >= 0, rel[np.arange(len(tk))[:, None], np.clip(tk, 0, None)], False)
    n_rel = rel.sum(axis=1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.concatenate([[0.0], np.cumsum(disc)])[np.minimum(n_rel, k)]
    ok = n_rel > 0
    return (hit.sum(axis=1) / k)[ok], ((hit * disc).sum(axis=1) / np.where(ok, ideal, 1))[ok]


def paired_bootstrap(per_user, pairs, n_boot=2000, seed=42):
    """95% bootstrap intervals for mean per-user differences.

    per_user: {name: (precision_array, ndcg_array)} on the same users in the same order.
    pairs:    [(a, b), ...] -> difference a - b.
    Returns rows (comparison, metric, mean difference, ci_low, ci_high, excludes_zero).
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(per_user.values()))[0])
    draws = rng.integers(0, n, size=(n_boot, n))
    rows = []
    for a, b in pairs:
        for mi, metric in enumerate(("Precision@10", "NDCG@10")):
            diff = per_user[a][mi] - per_user[b][mi]
            boots = diff[draws].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append((f"{a} - {b}", metric, float(diff.mean()), float(lo), float(hi), bool(lo > 0 or hi < 0)))
    return rows
