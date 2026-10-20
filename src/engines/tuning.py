"""Hyperparameter tuning on the VALIDATION set only (owner: Bijay).

Nothing in this module accepts R_test, so the test set cannot be tuned on by accident.
"""
import itertools

import numpy as np

from .cbf import cbf_scores, user_profiles
from .cf import item_cf_scores, item_similarity, iuf_weights
from .hybrid import hybrid_scores
from .suitability import top_k


def ndcg_at_k(topk, R_heldout, k=10):
    """Mean NDCG@k over users with at least one held-out item (binary relevance)."""
    rel = np.asarray(R_heldout) > 0
    users = np.where(rel.any(axis=1))[0]
    if len(users) == 0:
        return 0.0
    tk = topk[users, :k]
    hits = np.where(tk >= 0, rel[users[:, None], np.clip(tk, 0, None)], False)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * disc[None, :tk.shape[1]]).sum(axis=1)
    n_rel = np.minimum(rel[users].sum(axis=1), k)
    idcg = np.cumsum(disc)[n_rel - 1]
    return float((dcg / idcg).mean())


def precision_recall_at_k(topk, R_heldout, k=10):
    """Mean precision@k and recall@k over users with at least one held-out item."""
    rel = np.asarray(R_heldout) > 0
    users = np.where(rel.any(axis=1))[0]
    tk = topk[users, :k]
    hits = np.where(tk >= 0, rel[users[:, None], np.clip(tk, 0, None)], False).sum(axis=1)
    return float((hits / k).mean()), float((hits / rel[users].sum(axis=1)).mean())


def cold_fund_recall_at_k(topk, R_heldout, cold_flags, k=10):
    """Recall@k restricted to cold funds, over users with a held-out cold-fund interaction."""
    cold = np.asarray(cold_flags, dtype=bool)
    rel = np.asarray(R_heldout)[:, cold] > 0
    users = np.where(rel.any(axis=1))[0]
    if len(users) == 0:
        return 0.0
    cold_pos = np.full(len(cold), -1)
    cold_pos[cold] = np.arange(cold.sum())
    tk = topk[users, :k]
    pos = np.where(tk >= 0, cold_pos[np.clip(tk, 0, None)], -1)
    hit = (pos >= 0) & np.take_along_axis(rel[users], np.clip(pos, 0, None), axis=1)
    return float((hit.sum(axis=1) / rel[users].sum(axis=1)).mean())


def _sample_users(n_users, n_eval_users, seed):
    if n_eval_users is None or n_eval_users >= n_users:
        return np.arange(n_users)
    return np.sort(np.random.default_rng(seed).choice(n_users, n_eval_users, replace=False))


def tune(R_train, R_val, F, user_risk, fund_risk, grid=None, cold_flags=None, tolerance=0,
         apply_suitability=True, n_eval_users=None, seed=0, metric_fn=None, k_rec=10,
         recency=None, cold_recall_floor=0.5, verbose=False):
    """Tune CF neighborhood size k, shrinkage, the hybrid switching threshold and CBF weight on R_val.

    Stage 1: grid over (k, shrinkage) for the IUF-weighted adjusted-cosine item CF (Config C).
    Stage 2: with the best (k, shrinkage), grid over (min_interactions, cbf_weight) for the hybrid (Config E).
    grid keys: "k", "shrinkage", "min_interactions", "cbf_weight" (lists). metric_fn(topk, R_val) -> float
    defaults to NDCG@10; swap in the shared evaluation metric when available.

    Cold start: the hybrid must actually serve cold-start funds. With cold_flags given and
    cold_recall_floor = f, stage 2 maximizes the metric only among settings whose cold-fund
    recall@10 on R_val is at least f * (cold-fund recall of CBF-only). If no setting reaches the
    floor, the setting with the highest cold-fund recall is returned and best["floor_met"] is
    False. cold_recall_floor=None (or no cold_flags) tunes on the metric alone.

    Returns {"best": {...}, "cf_table": [...], "hybrid_table": [...]}.
    """
    grid = {"k": [10, 20, 50, 100], "shrinkage": [0, 10, 50], "min_interactions": [3, 5, 10, 20],
            "cbf_weight": [round(0.1 * i, 1) for i in range(11)], **(grid or {})}
    metric = metric_fn or (lambda tk, R_heldout: ndcg_at_k(tk, R_heldout, k=k_rec))
    users = _sample_users(R_train.shape[0], n_eval_users, seed)
    Rt, Rv = R_train[users], R_val[users]
    ur = np.asarray(user_risk)[users]
    w = iuf_weights(R_train)

    def evaluate(scores):
        tk = top_k(scores, Rt, ur, fund_risk, k=k_rec, tolerance=tolerance,
                   apply_suitability=apply_suitability)
        return float(metric(tk, Rv))

    cf_table = []
    for shrink in grid["shrinkage"]:
        sim = item_similarity(R_train, adjusted=True, shrinkage=shrink)
        for k in grid["k"]:
            scores = item_cf_scores(R_train, sim, k=k, fund_weights=w)[users]
            row = {"k": k, "shrinkage": shrink, "metric": evaluate(scores)}
            cf_table.append(row)
            if verbose:
                print("CF", row)
    best_cf = max(cf_table, key=lambda r: r["metric"])

    sim = item_similarity(R_train, adjusted=True, shrinkage=best_cf["shrinkage"])
    cf_all = item_cf_scores(R_train, sim, k=best_cf["k"], fund_weights=w)
    prof = user_profiles(R_train, F, recency=recency)
    cbf_all = cbf_scores(prof, F)
    use_floor = cold_flags is not None and cold_recall_floor is not None

    def cold_recall(scores):
        tk = top_k(scores, Rt, ur, fund_risk, k=k_rec, tolerance=tolerance,
                   apply_suitability=apply_suitability)
        return cold_fund_recall_at_k(tk, Rv, cold_flags, k=k_rec)

    cbf_cold = cold_recall(cbf_all[users]) if use_floor else None
    floor = cold_recall_floor * cbf_cold if use_floor else None
    hybrid_table = []
    for m, a in itertools.product(grid["min_interactions"], grid["cbf_weight"]):
        hs = hybrid_scores(R_train, cf_all, cbf_all, min_interactions=m, cold_flags=cold_flags,
                           cbf_weight=a)[users]
        row = {"min_interactions": m, "cbf_weight": a, "metric": evaluate(hs)}
        if use_floor:
            row["cold_recall"] = cold_recall(hs)
        hybrid_table.append(row)
        if verbose:
            print("Hybrid", row)
    floor_met = True
    if use_floor:
        feasible = [r for r in hybrid_table if r["cold_recall"] >= floor]
        floor_met = bool(feasible)
        best_h = (max(feasible, key=lambda r: r["metric"]) if feasible
                  else max(hybrid_table, key=lambda r: (r["cold_recall"], r["metric"])))
    else:
        best_h = max(hybrid_table, key=lambda r: r["metric"])

    best = {"k": best_cf["k"], "shrinkage": best_cf["shrinkage"],
            "min_interactions": best_h["min_interactions"], "cbf_weight": best_h["cbf_weight"],
            "cf_metric": best_cf["metric"], "hybrid_metric": best_h["metric"]}
    if use_floor:
        best.update({"hybrid_cold_recall": best_h["cold_recall"], "cbf_cold_recall": cbf_cold,
                     "cold_floor": floor, "floor_met": floor_met})
    return {"best": best, "cf_table": cf_table, "hybrid_table": hybrid_table}
