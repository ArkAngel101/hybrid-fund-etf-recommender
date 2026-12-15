"""Phase 2: is the item-CF baseline (Config C) well tuned? Re-run its tuning on a wider grid.

    python scripts/check_cf_grid.py

The midterm grid was k in {20, 50, 100, 200} x shrinkage in {0, 50, 200}, and the best k (200) sat
on the edge. This repeats stage 1 of src.engines.tuning.tune (same objective: NDCG@10 on the
VALIDATION split, all users, suitability filter at tolerance 0) with k up to the whole catalogue.
Stage 2 (hybrid) is held at the tuned midterm values so only CF is being searched.

Writes results/tables/tuning_cf_wide.csv and prints whether the midterm choice still wins.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_gen.load_data import load_data_v1                                  # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user          # noqa: E402
from src.engines.tuning import tune                                              # noqa: E402
from src.features.fund_features import build_feature_matrix                      # noqa: E402

GRID_K = [50, 100, 200, 300, 400, 599]
GRID_SHRINK = [0, 25, 50, 100, 200]


def main():
    t0 = time.time()
    P = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]
    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, R_val, _ = split_per_user(R, cold, seed=SEED)
    F = build_feature_matrix(d["fund_attributes"])
    res = tune(R_train, R_val, F, d["risk_level"], d["fund_risk"], cold_flags=cold, tolerance=0,
               apply_suitability=True, cold_recall_floor=None,
               grid={"k": GRID_K, "shrinkage": GRID_SHRINK,
                     "min_interactions": [P["min_interactions"]], "cbf_weight": [P["cbf_weight"]]})
    table = sorted(res["cf_table"], key=lambda r: -r["metric"])
    out = ROOT / "results" / "tables" / "tuning_cf_wide.csv"
    with open(out, "w") as fh:
        fh.write("k,shrinkage,ndcg10_val\n")
        for r in sorted(res["cf_table"], key=lambda r: (r["k"], r["shrinkage"])):
            fh.write(f"{r['k']},{r['shrinkage']},{r['metric']:.6f}\n")
    mid = next(r for r in table if r["k"] == P["k"] and r["shrinkage"] == P["shrinkage"])
    best = table[0]
    print("top 5 (validation NDCG@10):")
    for r in table[:5]:
        print(f"  k={r['k']:<4} shrinkage={r['shrinkage']:<4} {r['metric']:.4f}")
    print(f"midterm choice k={P['k']}, shrinkage={P['shrinkage']}: {mid['metric']:.4f} | "
          f"wide-grid best k={best['k']}, shrinkage={best['shrinkage']}: {best['metric']:.4f} "
          f"({best['metric'] - mid['metric']:+.4f})")
    print(f"wrote {out} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
