"""Tune Config F (MF + attribute-to-factor mapping) on the VALIDATION split only.

    python scripts/tune_mf_on_validation.py

Same protocol as the midterm (official split of data_v1, seed 42, suitability filter at tolerance 0,
the fixed sample of 2,000 users, k = 10). R_test is never used here.

Selection rule, fixed before the grid is run:
    maximise NDCG@10 on validation, subject to
      (1) cold-fund recall@10 >= that of Config D (CBF only) on the same validation users, and
      (2) catalogue coverage >= COVERAGE_FLOOR.
If no setting meets both, the best setting meeting (1) is taken and the run says so loudly.

Writes results/tuned_params_mf.json and results/tables/tuning_mf.csv.
"""
import csv
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                                               # noqa: E402

from src.data_gen.load_data import load_data_v1                                   # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user           # noqa: E402
from src.engines.mf import als_implicit, fit_mapping, valid_features              # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from evaluation import evaluate_one, sample_test_users                            # noqa: E402

K_EVAL, TOL, N_SAMPLE = 10, 0, 2000
#: Minimum share of the catalogue the recommendations must reach. Team decision: the midterm
#: item-CF (Config C) reached 0.525 and the hybrid 0.682; 0.40 keeps F within reach of C while
#: allowing some concentration. Change it here, rerun, and say so in the report.
COVERAGE_FLOOR = 0.40
ITERS = 15
GRID = {"mf_factors": [16, 32, 64], "mf_alpha": [10.0, 20.0, 40.0, 80.0],
        "mf_reg": [100.0, 200.0, 400.0], "map_reg": [0.0, 0.1]}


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

    cbf = ev(build_scores("D", R_train, F=F, cold_flags=cold, params=P1))
    cold_target = cbf["ColdRecall@10"]
    print(f"CBF-only validation cold recall (constraint 1): {cold_target:.4f} | "
          f"coverage floor (constraint 2): {COVERAGE_FLOOR}")

    warm = (R_train > 0).sum(axis=0) > 0
    ok = valid_features(F)
    rows = []
    for f, a, reg in itertools.product(GRID["mf_factors"], GRID["mf_alpha"], GRID["mf_reg"]):
        U, V = als_implicit(R_train, factors=f, reg=reg, alpha=a, iters=ITERS, seed=SEED)
        for mreg in GRID["map_reg"]:
            V_map = fit_mapping(F, V, warm & ok, method="linear", reg=mreg)
            S = U @ np.where(warm[:, None], V, V_map).T          # K = 0, same as mf_map_scores
            r = ev((S - S.min()).astype(np.float32))
            row = {"mf_factors": f, "mf_alpha": a, "mf_reg": reg, "map_reg": mreg,
                   "ndcg10_val": r["NDCG@10"], "precision10_val": r["Precision@10"],
                   "coverage_val": r["Coverage"], "cold_recall10_val": r["ColdRecall@10"]}
            row["meets_cold"] = row["cold_recall10_val"] >= cold_target
            row["meets_coverage"] = row["coverage_val"] >= COVERAGE_FLOOR
            rows.append(row)
            print(f"  f={f:<3} a={a:<5g} reg={reg:<5g} map_reg={mreg:<4g} NDCG {r['NDCG@10']:.4f} "
                  f"Cov {r['Coverage']:.3f} ColdR {r['ColdRecall@10']:.4f}"
                  f"{'  <- meets both' if row['meets_cold'] and row['meets_coverage'] else ''}",
                  flush=True)

    both = [r for r in rows if r["meets_cold"] and r["meets_coverage"]]
    fallback = not both
    pool = both or [r for r in rows if r["meets_cold"]] or rows
    best = max(pool, key=lambda r: r["ndcg10_val"])
    if fallback:
        print("\n!! no setting met both constraints; picked the best one meeting the cold constraint")

    params = {k: best[k] for k in GRID}
    params.update({"mf_iters": ITERS, "map_method": "linear", "mf_K": 0})
    out = ROOT / "results"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    json.dump({"params": params, "tuned_on": "validation only", "seed": SEED,
               "suitability_tolerance": TOL, "n_users": len(idx), "k": K_EVAL,
               "rule": "max NDCG@10 s.t. cold recall >= CBF-only and coverage >= floor",
               "coverage_floor": COVERAGE_FLOOR, "cbf_cold_recall_val": cold_target,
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
    print(f"{len(both)} of {len(rows)} settings met both constraints | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
