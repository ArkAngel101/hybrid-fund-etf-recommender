"""Run configurations A-E on data_v1 and write every table and figure the report needs.

    python scripts/run_experiments.py

Writes results/tables/*.csv and results/figures/*.png. Nothing here touches the truth file.
R_test is read once, at the end, for the headline table only; the sweeps use R_val.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_gen.load_data import load_data_v1                      # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user, validate_splits  # noqa: E402
from src.engines.pipeline import build_scores, score_builder         # noqa: E402
from src.engines.suitability import suitability_mask                 # noqa: E402
from src.features.fund_features import build_feature_matrix          # noqa: E402
from src.features.popularity import popularity_scores                # noqa: E402
from evaluation import (activity_bins, by_activity_level, noise_band,  # noqa: E402
                        plot_by_activity, plot_config_comparison, plot_sweeps,
                        plot_tradeoff, random_reference, results_table, run_configs,
                        sample_test_users, save_breakdown, save_table, sweep)

K = 10
N_SAMPLE = 2000
TOL = 0                      # suitability: fund_risk <= user_risk + tolerance

t0 = time.time()
d = load_data_v1()
R, risk_level, fund_risk = d["R"], d["risk_level"], d["fund_risk"]
attrs = d["fund_attributes"]
print(f"data_v1  R{R.shape}  seed={d.get('seed')}  density={(R > 0).mean():.3%}")

cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=fund_risk)
R_train, R_val, R_test = split_per_user(R, cold, seed=SEED)
checks = validate_splits(R, R_train, R_val, R_test, cold)
for name, ok in checks.items():
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
assert all(checks.values()), "split failed validation"

per_user = (R > 0).sum(axis=1)
frac_v = (R_val > 0).sum(axis=1) / np.maximum(per_user, 1)
frac_t = (R_test > 0).sum(axis=1) / np.maximum(per_user, 1)
print(f"  cold funds {int(cold.sum())}   realized val {frac_v.mean():.3f}  test {frac_t.mean():.3f}"
      f"   train interactions/user mean {(R_train > 0).sum(axis=1).mean():.2f}")

F = build_feature_matrix(attrs)
print(f"  F{F.shape}   {time.time() - t0:.1f}s")

allowed = suitability_mask(risk_level, fund_risk, tolerance=TOL)
print(f"  suitability at tolerance {TOL}: {allowed.mean():.1%} of (user, fund) pairs eligible")

# ---------------------------------------------------------------- configs
t1 = time.time()
scores = {
    "A popularity":          popularity_scores(R_train),
    "B item-CF cosine":      build_scores("B", R_train, F=F, cold_flags=cold),
    "C item-CF IUF adj":     build_scores("C", R_train, F=F, cold_flags=cold),
    "D CBF only":            build_scores("D", R_train, F=F, cold_flags=cold),
    "E hybrid":              build_scores("E", R_train, F=F, cold_flags=cold),
}
print(f"\nscores built in {time.time() - t1:.1f}s")
refs = {"-- random": random_reference(R.shape, seed=SEED).astype(np.float32)}

idx = sample_test_users(R.shape[0], N_SAMPLE, seed=SEED)
print(f"evaluation sample: {len(idx)} users, seed {SEED}, k={K}\n")

print("=== unfiltered (no suitability) ===")
res = run_configs({**scores, **refs}, R_train, R_test, cold, idx, F=F, k=K)
results_table(res, save_as="configs_unfiltered.csv")

print("\n=== with the suitability filter ===")
res_f = run_configs({**scores, **refs}, R_train, R_test, cold, idx, F=F, k=K, allowed=allowed)
results_table(res_f, save_as="configs_suitability.csv")

print("\n2SE noise bands on Precision@10:")
for r in res["rows"]:
    print(f"  {r['config']:<22} {r['Precision@10']:.4f} +/- {noise_band(r['Precision@10'], res['n_users']):.4f}")

# ---------------------------------------------------------------- breakdown
print("\n=== Precision@10 by user activity ===")
bd = by_activity_level(scores, R_train, R_test, activity_bins(R_train, 4), k=K, user_idx=idx)
for b in bd:
    print("  " + b["bin"].ljust(10) + f"n={b['n_users']:<6}"
          + "".join(f"{b[n]:.4f}".rjust(12) for n in sorted(scores)))
save_breakdown(bd, "by_activity.csv")

# ---------------------------------------------------------------- sweeps (validation only)
print("\n=== sensitivity, validation set ===")
sw_k = sweep("k", [20, 50, 100], score_builder("C", "k", R_train, F=F, cold_flags=cold),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
for r in sw_k["rows"]:
    print(f"  C, k={r['k']:<5} Precision@10 {r['Precision@10']:.4f}  Coverage {r['Coverage']:.4f}")
save_table(sw_k, "sweep_k.csv")

sw_m = sweep("min_interactions", [3, 5, 7, 9],
             score_builder("E", "min_interactions", R_train, F=F, cold_flags=cold),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
for r in sw_m["rows"]:
    print(f"  E, min_int={r['min_interactions']:<3} Precision@10 {r['Precision@10']:.4f}"
          f"  ColdRecall {r['ColdRecall@10']:.4f}")
save_table(sw_m, "sweep_min_interactions.csv")

# ---------------------------------------------------------------- figures
print()
plot_config_comparison(res, save_as="configs.png")
plot_tradeoff(res, save_as="tradeoff.png")
plot_by_activity(bd, save_as="by_activity.png")
plot_sweeps([sw_k, sw_m], save_as="sweeps.png")
print(f"\ntotal {time.time() - t0:.1f}s")

# ---------------------------------------------------------------- failure-mode audit
print()
from src.features.failure_audit import audit_failure_modes, format_audit, save_audit  # noqa: E402
audit = audit_failure_modes(res, breakdown=bd)
print(format_audit(audit))
save_audit(audit, ROOT / "results" / "tables" / "failure_mode_audit.txt")
