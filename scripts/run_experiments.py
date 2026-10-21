"""Run configurations A-E on data_v1 and write every table and figure the report needs.

    python scripts/run_experiments.py

Writes results/tables/*.csv and results/figures/*.png. Nothing here touches the truth file.
R_test is read once, at the end, for the headline table only; the sweeps use R_val.
"""
import json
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

# Parameters chosen on VALIDATION only by scripts/tune_on_validation.py. Without that file the
# engine defaults in src/engines/pipeline.py are used, and the table says so.
_tuned = ROOT / "results" / "tuned_params.json"
P = json.load(open(_tuned))["params"] if _tuned.exists() else {}
print(f"engine parameters: {P if P else 'defaults (run scripts/tune_on_validation.py first)'}")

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
    "B item-CF cosine":      build_scores("B", R_train, F=F, cold_flags=cold, params=P),
    "C item-CF IUF adj":     build_scores("C", R_train, F=F, cold_flags=cold, params=P),
    "D CBF only":            build_scores("D", R_train, F=F, cold_flags=cold, params=P),
    "E hybrid":              build_scores("E", R_train, F=F, cold_flags=cold, params=P),
}
print(f"\nscores built in {time.time() - t1:.1f}s")
refs = {"-- random": random_reference(R.shape, seed=SEED).astype(np.float32),
        # comparison only: Config C with the textbook centering (user mean over touched funds only)
        "-- C textbook centering": build_scores("C", R_train, F=F, cold_flags=cold, params={**P, "center": "observed"})}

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
sw_k = sweep("k", [20, 50, 100, 200], score_builder("C", "k", R_train, F=F, cold_flags=cold, **{a: b for a, b in P.items() if a != "k"}),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
for r in sw_k["rows"]:
    print(f"  C, k={r['k']:<5} Precision@10 {r['Precision@10']:.4f}  Coverage {r['Coverage']:.4f}")
save_table(sw_k, "sweep_k.csv")

sw_m = sweep("min_interactions", [3, 5, 7, 9],
             score_builder("E", "min_interactions", R_train, F=F, cold_flags=cold, **{a: b for a, b in P.items() if a != "min_interactions"}),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
for r in sw_m["rows"]:
    print(f"  E, min_int={r['min_interactions']:<3} Precision@10 {r['Precision@10']:.4f}"
          f"  ColdRecall {r['ColdRecall@10']:.4f}")
save_table(sw_m, "sweep_min_interactions.csv")

# ---------------------------------------------------------------- cold-start trade-off (validation)
# The tuned cbf_weight sits on the cold-recall floor; this sweep shows the whole accuracy / cold-start
# curve so the choice is visible and can be moved. Validation only.
sw_w = sweep("cbf_weight", [round(0.1 * i, 1) for i in range(11)],
             score_builder("E", "cbf_weight", R_train, F=F, cold_flags=cold,
                           **{a: b for a, b in P.items() if a != "cbf_weight"}),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
print("\n=== E: CBF blend weight, validation, suitability filter on ===")
for r in sw_w["rows"]:
    print(f"  cbf_weight={r['cbf_weight']:<4} NDCG@10 {r['NDCG@10']:.4f}  Precision@10 {r['Precision@10']:.4f}"
          f"  ColdRecall {r['ColdRecall@10']:.4f}")
save_table(sw_w, "sweep_cbf_weight.csv")

# ---------------------------------------------------------------- paired differences (test, same users)
from src.evaluation.metrics import top_k as _top_k                    # noqa: E402


def per_user(scores_m, filt):
    """Per-user Precision@10 and NDCG@10 over users with a held-out item (same users for every config)."""
    tk = _top_k(scores_m[idx], R_train[idx], k=K, allowed=allowed[idx] if filt else None)
    rel = R_test[idx] > 0
    hit = np.where(tk >= 0, rel[np.arange(len(idx))[:, None], np.clip(tk, 0, None)], False)
    n_rel = rel.sum(axis=1)
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    ideal = np.concatenate([[0.0], np.cumsum(disc)])[np.minimum(n_rel, K)]
    ok = n_rel > 0
    return (hit.sum(axis=1) / K)[ok], ((hit * disc).sum(axis=1) / np.where(ok, ideal, 1))[ok]


rng = np.random.default_rng(SEED)
pairs = [("C", "A"), ("B", "A"), ("E", "A"), ("E", "C"), ("C", "B")]
key = {"A": "A popularity", "B": "B item-CF cosine", "C": "C item-CF IUF adj", "E": "E hybrid"}
rows_pd = []
print("\n=== paired bootstrap (2,000 resamples of the 2,000 test users), difference in the metric ===")
for filt in (False, True):
    pu = {c: per_user(scores[key[c]], filt) for c in "ABCE"}
    n = len(pu["A"][0])
    draws = rng.integers(0, n, size=(2000, n))
    for a, b in pairs:
        for mi, mname in enumerate(("Precision@10", "NDCG@10")):
            diff = pu[a][mi] - pu[b][mi]
            boots = diff[draws].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows_pd.append((("filtered" if filt else "unfiltered"), f"{a} - {b}", mname, diff.mean(), lo, hi))
            print(f"  {'filtered  ' if filt else 'unfiltered'} {a}-{b}  {mname:<13} {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                  f"  {'excludes 0' if (lo > 0 or hi < 0) else 'includes 0'}")
TABLEDIR_ = ROOT / "results" / "tables"
with open(TABLEDIR_ / "paired_differences.csv", "w") as fh:
    fh.write("setting,comparison,metric,mean_difference,ci95_low,ci95_high\n")
    for r in rows_pd:
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.6f},{r[4]:.6f},{r[5]:.6f}\n")
print(f"saved {TABLEDIR_ / 'paired_differences.csv'}")

# ---------------------------------------------------------------- figures
print()
plot_config_comparison(res, save_as="configs.png")
plot_tradeoff(res, save_as="tradeoff.png")
plot_by_activity(bd, save_as="by_activity.png")
plot_sweeps([sw_k, sw_m, sw_w], save_as="sweeps.png")
print(f"\ntotal {time.time() - t0:.1f}s")
