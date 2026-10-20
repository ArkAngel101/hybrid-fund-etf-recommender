"""Dev run of Bijay's engines on the TEMPORARY ml-100k stand-in data (validation split only).

Usage (from repo root):  python scripts/run_engines_dev.py
Never reads R_test. Config A here is a quick reference only; the real baseline is Khushi's.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engines.cbf import cbf_scores, user_profiles                       # noqa: E402
from src.engines.cf import item_cf_scores, item_similarity, iuf_weights, user_cf_scores  # noqa: E402
from src.engines.dev_data_ml100k import build_dev_dataset                   # noqa: E402
from src.engines.hybrid import hybrid_scores                                 # noqa: E402
from src.engines.suitability import top_k                                    # noqa: E402
from src.engines.tuning import ndcg_at_k, precision_recall_at_k, tune        # noqa: E402

K = 10


def report(name, scores, d, tolerance, suitability):
    tk = top_k(scores, d["R_train"], d["user_risk"], d["fund_risk"], k=K, tolerance=tolerance,
               apply_suitability=suitability)
    p, r = precision_recall_at_k(tk, d["R_val"], K)
    n = ndcg_at_k(tk, d["R_val"], K)
    cov = len(np.unique(tk[tk >= 0])) / d["R"].shape[1]
    cold_rel = (d["R_val"][:, d["cold_flags"]] > 0)
    in_cold = np.isin(tk, np.where(d["cold_flags"])[0])
    users = cold_rel.any(axis=1)
    hits = np.array([len(set(tk[u][in_cold[u]]) & set(np.where(d["cold_flags"])[0][cold_rel[u]]))
                     for u in np.where(users)[0]])
    cold_recall = float((hits / cold_rel[users].sum(axis=1)).mean())
    print(f"{name:<34} P@10={p:.4f} R@10={r:.4f} NDCG@10={n:.4f} cov={cov:.3f} coldR@10={cold_recall:.4f}")


def main():
    t0 = time.time()
    d = build_dev_dataset(seed=42)
    R_train = d["R_train"]
    dens = (d["R"] > 0).mean()
    print(f"R {d['R'].shape} density={dens:.3%} | train/val/test nnz = "
          f"{(R_train > 0).sum()}/{(d['R_val'] > 0).sum()}/{(d['R_test'] > 0).sum()} | "
          f"cold funds={d['cold_flags'].sum()} | user_risk counts={np.bincount(d['user_risk'])[1:]} "
          f"fund_risk counts={np.bincount(d['fund_risk'])[1:]}")

    res = tune(R_train, d["R_val"], d["F"], d["user_risk"], d["fund_risk"], cold_flags=d["cold_flags"],
               tolerance=1, recency=d["recency_train"])
    best = res["best"]
    print("tuned on validation:", best)

    w = iuf_weights(R_train)
    sim_plain = item_similarity(R_train, adjusted=False)
    sim_adj = item_similarity(R_train, adjusted=True, shrinkage=best["shrinkage"])
    cf_plain = item_cf_scores(R_train, sim_plain, k=best["k"])
    cf_iuf = item_cf_scores(R_train, sim_adj, k=best["k"], fund_weights=w)
    cbf = cbf_scores(user_profiles(R_train, d["F"], recency=d["recency_train"]), d["F"])
    hyb = hybrid_scores(R_train, cf_iuf, cbf, min_interactions=best["min_interactions"],
                        cold_flags=d["cold_flags"], cbf_weight=best["cbf_weight"])
    hyb_pure = hybrid_scores(R_train, cf_iuf, cbf, min_interactions=best["min_interactions"],
                             cold_flags=d["cold_flags"], cbf_weight=1.0)
    pop = np.tile(R_train.sum(axis=0), (R_train.shape[0], 1)).astype(np.float32)
    ucf = user_cf_scores(R_train, d["user_risk"], k=best["k"])

    print("\n-- validation, no suitability filter --")
    for name, s in [("A popularity (reference)", pop), ("B item-CF plain cosine", cf_plain),
                    ("C item-CF adj-cosine + IUF", cf_iuf), ("D CBF only", cbf),
                    ("E hybrid (tuned cbf_weight)", hyb), ("E hybrid (pure CBF re-rank)", hyb_pure), ("(user-CF risk neighbors)", ucf)]:
        report(name, s, d, 1, False)
    print("\n-- validation, hybrid with suitability filter --")
    report("E hybrid + suitability tol=1", hyb, d, 1, True)
    report("E hybrid + suitability tol=0", hyb, d, 0, True)
    print(f"\ndone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
