"""Tune Config F (MF + attribute-to-factor mapping) on the VALIDATION split only.

    python scripts/tune_mf_on_validation.py

Same protocol as the midterm (official split of data_v1, seed 42, suitability filter at tolerance 0,
the fixed sample of 2,000 users, k = 10). R_test is never used here.

Selection rule (src/engines/tuning_mf.py), fixed before the grid is run:
    maximise NDCG@10 on validation, subject to
      (1) cold-fund recall@10 >= that of the content-based baseline on the same validation users
          (the stricter of original Config D and Guanglei's tuned CBF, Config Dt), and
      (2) catalogue coverage >= COVERAGE_FLOOR.
If no setting meets both, the best setting meeting (1) is taken and the run says so loudly.

Writes results/tuned_params_mf.json and results/tables/tuning_mf.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_gen.load_data import load_data_v1                                   # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user           # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.engines.tuning_mf import COVERAGE_FLOOR, GRID, tune_mf                   # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from evaluation import evaluate_one, sample_test_users                            # noqa: E402

K_EVAL, TOL, N_SAMPLE = 10, 0, 2000


def main():
    t0 = time.time()
    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, R_val, _ = split_per_user(R, cold, seed=SEED)        # R_test never used here
    F = build_feature_matrix(d["fund_attributes"])
    allowed = suitability_mask(d["risk_level"], d["fund_risk"], tolerance=TOL)
    idx = sample_test_users(R.shape[0], N_SAMPLE, seed=SEED)
    P1 = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]

    def ev(S):
        return evaluate_one("x", S[idx], R_train[idx], R_val[idx], cold_flags=cold, F=F,
                            k=K_EVAL, allowed=allowed[idx])

    cold_d = ev(build_scores("D", R_train, F=F, cold_flags=cold, params=P1))["ColdRecall@10"]
    cold_dt = ev(build_scores("Dt", R_train, fund_attributes=d["fund_attributes"]))["ColdRecall@10"]
    cold_target = max(cold_d, cold_dt)
    print(f"validation cold recall: D {cold_d:.4f}, Dt {cold_dt:.4f}")
    print(f"CBF validation cold recall (constraint 1): {cold_target:.4f} | "
          f"coverage floor (constraint 2): {COVERAGE_FLOOR}")
    res = tune_mf(R_train, F, ev, cold_target, verbose=True)
    rows, best, params, fallback = res["rows"], res["best"], res["params"], res["fallback_used"]
    if fallback:
        print("\n!! no setting met both constraints; picked the best one meeting the cold constraint")

    out = ROOT / "results"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    json.dump({"params": params, "tuned_on": "validation only", "seed": SEED,
               "suitability_tolerance": TOL, "n_users": len(idx), "k": K_EVAL,
               "rule": "max NDCG@10 s.t. cold recall >= max(D, Dt) and coverage >= floor",
               "coverage_floor": COVERAGE_FLOOR, "cbf_cold_recall_val": cold_target, "cbf_d_cold_recall_val": cold_d,
               "cbf_dt_cold_recall_val": cold_dt,
               "fallback_used": fallback, "grid": GRID,
               "validation": {k: best[k] for k in ("ndcg10_val", "precision10_val",
                                                   "coverage_val", "cold_recall10_val")}},
              open(out / "tuned_params_mf.json", "w"), indent=2)
    with open(out / "tables" / "tuning_mf.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nbest: {params}\n      {best}")
    n_both = sum(r["meets_cold"] and r["meets_coverage"] for r in rows)
    print(f"{n_both} of {len(rows)} settings met both constraints | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
