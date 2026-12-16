"""Robustness across resplits: do the Phase 2 conclusions survive a different cold-fund holdout and split?

    python scripts/robustness_phase2.py

Parameters stay frozen (results/tuned_params.json, results/tuned_params_mf.json, cbf_tuned.TUNED_PARAMS);
nothing is re-tuned. For each split seed, a fresh set of 60 cold funds is held out and every investor's
interactions are re-split, then C, D, Dt, E and F are scored on the test part for the same 2,000 investors,
k = 10, suitability filter on. Seed 42 is the official split, so its row equals results/phase2/.

Writes results/phase2/robustness.csv (one row per seed and config) and robustness_summary.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                                               # noqa: E402

from src.data_gen.load_data import load_data_v1                                   # noqa: E402
from src.data_split.splits import make_cold_flags, split_per_user, validate_splits  # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from evaluation import run_configs, sample_test_users                             # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
METRICS = ["NDCG@10", "Precision@10", "Coverage", "ColdRecall@10"]
OUT = ROOT / "results" / "phase2"


def main():
    t0 = time.time()
    P1 = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]
    PF = json.load(open(ROOT / "results" / "tuned_params_mf.json"))["params"]
    d = load_data_v1()
    R, fa = d["R"], d["fund_attributes"]
    F = build_feature_matrix(fa)
    allowed = suitability_mask(d["risk_level"], d["fund_risk"], tolerance=0)
    idx = sample_test_users(R.shape[0], 2000, seed=42)
    rows = []
    for seed in SEEDS:
        cold = make_cold_flags(R, n_cold=60, seed=seed, fund_risk=d["fund_risk"])
        R_train, R_val, R_test = split_per_user(R, cold, seed=seed)
        assert all(validate_splits(R, R_train, R_val, R_test, cold).values())
        scores = {
            "C item-CF IUF adj":  build_scores("C", R_train, F=F, cold_flags=cold, params=P1),
            "D CBF only":         build_scores("D", R_train, F=F, cold_flags=cold, params=P1),
            "Dt CBF tuned":       build_scores("Dt", R_train, fund_attributes=fa),
            "E hybrid (Phase 1)": build_scores("E", R_train, F=F, cold_flags=cold, params=P1),
            "F MF + mapping":     build_scores("F", R_train, F=F, params=PF),
        }
        res = run_configs(scores, R_train, R_test, cold, idx, F=F, k=10, allowed=allowed)
        for r in res["rows"]:
            rows.append({"seed": seed, "config": r["config"], **{m: r[m] for m in METRICS}})
        f = {r["config"]: r for r in res["rows"]}
        print(f"seed {seed}: F NDCG {f['F MF + mapping']['NDCG@10']:.4f} vs E {f['E hybrid (Phase 1)']['NDCG@10']:.4f} | "
              f"cold F {f['F MF + mapping']['ColdRecall@10']:.4f}, Dt {f['Dt CBF tuned']['ColdRecall@10']:.4f}, "
              f"E {f['E hybrid (Phase 1)']['ColdRecall@10']:.4f} | {time.time() - t0:.0f}s")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "robustness.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "config"] + METRICS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    summ = []
    by = lambda c, m: np.array([r[m] for r in rows if r["config"] == c])   # noqa: E731
    for c in dict.fromkeys(r["config"] for r in rows):
        summ.append({"config": c, **{f"{m}_{s}": f"{fn(by(c, m)):.6f}" for m in METRICS
                                     for s, fn in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1)))}})
    F_, E_, Dt_ = "F MF + mapping", "E hybrid (Phase 1)", "Dt CBF tuned"
    wins = {"F_beats_E_NDCG": int((by(F_, "NDCG@10") > by(E_, "NDCG@10")).sum()),
            "F_beats_E_cold": int((by(F_, "ColdRecall@10") > by(E_, "ColdRecall@10")).sum()),
            "F_minus_Dt_cold_min": float((by(F_, "ColdRecall@10") - by(Dt_, "ColdRecall@10")).min()),
            "F_minus_Dt_cold_max": float((by(F_, "ColdRecall@10") - by(Dt_, "ColdRecall@10")).max()),
            "F_minus_E_NDCG_min": float((by(F_, "NDCG@10") - by(E_, "NDCG@10")).min()),
            "F_minus_E_NDCG_max": float((by(F_, "NDCG@10") - by(E_, "NDCG@10")).max()),
            "n_seeds": len(SEEDS)}
    with open(OUT / "robustness_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    json.dump(wins, open(OUT / "robustness_wins.json", "w"), indent=2)
    print("\nmean (sd) over", len(SEEDS), "splits:")
    for s in summ:
        print(f"  {s['config']:<20} " + "  ".join(f"{m} {float(s[m + '_mean']):.4f} ({float(s[m + '_sd']):.4f})"
                                                for m in METRICS))
    print(wins, f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
