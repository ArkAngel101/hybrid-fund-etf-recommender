"""Run configurations A-E on data_v1 with a TEMPORARY split and placeholder features.

    python scripts/run_engines_v1.py

TEMP: the split below stands in for Guanglei's official split_per_user/make_cold_flags and the feature
matrix stands in for Khushi's build_feature_matrix. Numbers are for development only, not for the
report. Everything is scored on the VALIDATION split; R_test is never read.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_gen.load_data import load_data_v1                                  # noqa: E402
from src.engines.pipeline import build_scores, score_builder                      # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.engines.tuning import tune                                               # noqa: E402
from src.evaluation.breakdowns import activity_bins, by_activity_level, sweep     # noqa: E402
from src.evaluation.runner import results_table, run_configs, sample_test_users   # noqa: E402
from src.features.popularity import popularity_scores                             # noqa: E402

SPLIT_SEED, SAMPLE_SEED, TOL = 1, 0, 1


def temp_split(R, seed, n_cold=60, frac=0.2):
    """Uniform cold funds, per-user rounded 20/20 holdout; cold-fund interactions go to val/test."""
    rng = np.random.default_rng(seed)
    cold = np.zeros(R.shape[1], bool)
    cold[rng.choice(R.shape[1], n_cold, replace=False)] = True
    tr, va, te = (np.zeros_like(R) for _ in range(3))
    for u in range(R.shape[0]):
        w = rng.permutation(np.where((R[u] > 0) & ~cold)[0])
        n, k = len(w), int(round(frac * len(w)))
        te[u, w[:k]], va[u, w[k:2 * k]], tr[u, w[2 * k:]] = R[u, w[:k]], R[u, w[k:2 * k]], R[u, w[2 * k:]]
        c = np.where((R[u] > 0) & cold)[0]
        to_val = rng.random(len(c)) < 0.5
        va[u, c[to_val]], te[u, c[~to_val]] = R[u, c[to_val]], R[u, c[~to_val]]
    return tr, va, te, cold


def placeholder_features(fa):
    """TEMP stand-in for Khushi's F: one-hot category/region/asset class + scaled risk and expense."""
    oh = lambda a, n: np.eye(n, dtype=np.float32)[a]
    return np.hstack([oh(fa["category"], len(fa["category_names"])), oh(fa["region"], len(fa["region_names"])),
                      oh(fa["asset_class"], len(fa["asset_class_names"])),
                      ((fa["risk_level"] - 1) / 4.0)[:, None], (fa["expense_ratio"] / 1.9)[:, None]]).astype(np.float32)


def main():
    t0 = time.time()
    d = load_data_v1()
    R, ur, fr = d["R"], d["risk_level"], d["fund_risk"]
    Rtr, Rva, _Rte_unused, cold = temp_split(R, SPLIT_SEED)
    F = placeholder_features(d["fund_attributes"])
    print(f"data_v1 {R.shape} | TEMP split seed {SPLIT_SEED}: train/val nnz {int((Rtr > 0).sum())}/{int((Rva > 0).sum())}, "
          f"cold funds {int(cold.sum())} | F {F.shape} (placeholder) | TEST SPLIT NOT USED")

    grid = {"k": [20, 50, 100, 200], "shrinkage": [0, 50, 200], "min_interactions": list(range(3, 10)),
            "cbf_weight": [round(0.1 * i, 1) for i in range(11)]}
    res = tune(Rtr, Rva, F, ur, fr, grid=grid, cold_flags=cold, tolerance=TOL)
    best = res["best"]
    print("\ntuned on validation:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()})
    print("min_interactions x cbf_weight is searched jointly; CF-only (k, shrinkage) table:")
    for r in sorted(res["cf_table"], key=lambda r: -r["metric"])[:3]:
        print("  ", r)

    p = {k: best[k] for k in ("k", "shrinkage", "min_interactions", "cbf_weight")}
    mats = {"A": popularity_scores(Rtr), "B": build_scores("B", Rtr, params=p),
            "C": build_scores("C", Rtr, params=p),
            "C_obs": build_scores("C", Rtr, params={**p, "center": "observed"}),   # textbook centering, comparison only
            "D": build_scores("D", Rtr, F=F, params=p),
            "E": build_scores("E", Rtr, F=F, cold_flags=cold, params=p)}
    idx = sample_test_users(R.shape[0], 2000, seed=SAMPLE_SEED)
    print(f"\n== validation, {len(idx)} users (seed {SAMPLE_SEED}), no suitability filter ==")
    results_table(run_configs(mats, Rtr, Rva, cold, idx, F=F))
    allowed = suitability_mask(ur, fr, TOL)[idx]            # pre-sliced to idx: run_configs does not slice it
    print(f"\n== same, suitability filter on every config (fund_risk <= user_risk + {TOL}) ==")
    results_table(run_configs(mats, Rtr, Rva, cold, idx, F=F, allowed=allowed))

    print("\n== sensitivity (validation): hybrid switching threshold min_interactions ==")
    fn = score_builder("E", "min_interactions", Rtr, F=F, cold_flags=cold, **{k: v for k, v in p.items() if k != "min_interactions"})
    sw = sweep("min_interactions", list(range(3, 10)), fn, Rtr, Rva, cold, F=F, user_idx=idx)
    for r in sw["rows"]:
        print(f"  min_interactions={r['min_interactions']}  P@10={r['Precision@10']:.4f}  NDCG@10={r['NDCG@10']:.4f}  "
              f"coldR@10={r['ColdRecall@10']:.4f}  users switched to CBF={(np.asarray(Rtr > 0).sum(1) < r['min_interactions']).sum()}")
    print("\n== sensitivity (validation): CF neighbourhood size k, config C ==")
    fk = score_builder("C", "k", Rtr, shrinkage=p["shrinkage"])
    for r in sweep("k", [10, 20, 50, 100, 200, 400], fk, Rtr, Rva, cold, F=F, user_idx=idx)["rows"]:
        print(f"  k={r['k']:<4} P@10={r['Precision@10']:.4f}  NDCG@10={r['NDCG@10']:.4f}  coverage={r['Coverage']:.3f}")
    print("\n== precision by user activity level (validation) ==")
    for r in by_activity_level(mats, Rtr, Rva, activity_bins(Rtr), user_idx=idx):
        print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
