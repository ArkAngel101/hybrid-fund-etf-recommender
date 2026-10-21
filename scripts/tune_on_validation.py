"""Tune the engines on the VALIDATION split only, on the official split of data_v1.

    python scripts/tune_on_validation.py

Tunes neighbourhood size k, shrinkage, the hybrid switching threshold min_interactions and the CBF
blend weight with src.engines.tuning.tune (objective NDCG@10 on R_val, with the hybrid required to
reach a cold-fund recall floor). R_test is never loaded here. Writes results/tuned_params.json and
results/tables/tuning_cf.csv, tuning_hybrid.csv; scripts/run_experiments.py picks the parameters up.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                              # noqa: E402

from src.data_gen.load_data import load_data_v1                                  # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user          # noqa: E402
from src.engines.tuning import tune                                              # noqa: E402
from src.features.fund_features import build_feature_matrix                      # noqa: E402

TOL = 0                    # suitability: fund_risk <= user_risk + tolerance (strict)
FLOOR = 0.5                # hybrid must reach >= 50% of CBF-only cold-fund recall
GRID = {"k": [20, 50, 100, 200], "shrinkage": [0, 50, 200], "min_interactions": list(range(3, 10)),
        "cbf_weight": [round(0.1 * i, 1) for i in range(11)]}


def main():
    t0 = time.time()
    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, R_val, _ = split_per_user(R, cold, seed=SEED)      # R_test is built by the split but never used here
    F = build_feature_matrix(d["fund_attributes"])
    print(f"F {F.shape} | train/val nnz {int((R_train > 0).sum())}/{int((R_val > 0).sum())} | "
          f"suitability tolerance {TOL} | cold-recall floor {FLOOR} x CBF-only")
    res = tune(R_train, R_val, F, d["risk_level"], d["fund_risk"], grid=GRID, cold_flags=cold,
               tolerance=TOL, apply_suitability=True, cold_recall_floor=FLOOR)
    best = res["best"]
    print("\nbest:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()})

    out = ROOT / "results"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    params = {k: best[k] for k in ("k", "shrinkage", "min_interactions", "cbf_weight")}
    json.dump({"params": params, "tuned_on": "validation only", "seed": SEED, "suitability_tolerance": TOL,
               "cold_recall_floor": FLOOR, "grid": GRID,
               "validation": {k: v for k, v in best.items() if k not in params}},
              open(out / "tuned_params.json", "w"), indent=2)
    with open(out / "tables" / "tuning_cf.csv", "w") as fh:
        fh.write("k,shrinkage,ndcg10_val\n")
        for r in res["cf_table"]:
            fh.write(f"{r['k']},{r['shrinkage']},{r['metric']:.6f}\n")
    with open(out / "tables" / "tuning_hybrid.csv", "w") as fh:
        fh.write("min_interactions,cbf_weight,ndcg10_val,cold_recall10_val\n")
        for r in res["hybrid_table"]:
            fh.write(f"{r['min_interactions']},{r['cbf_weight']},{r['metric']:.6f},{r['cold_recall']:.6f}\n")
    print("\nCF grid (top 5 by NDCG@10 on validation):")
    for r in sorted(res["cf_table"], key=lambda r: -r["metric"])[:5]:
        print("  ", r)
    print("hybrid settings meeting the cold-recall floor (top 5 by NDCG@10):")
    ok = [r for r in res["hybrid_table"] if r["cold_recall"] >= best["cold_floor"]]
    for r in sorted(ok, key=lambda r: -r["metric"])[:5]:
        print("  ", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"\nwrote {out / 'tuned_params.json'} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
