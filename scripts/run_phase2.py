"""Phase 2 test-set run: baselines A, C, D, Dt (tuned CBF), E and the advanced Config F, plus F ablations.

    python scripts/tune_on_validation.py      # Phase 1 params (results/tuned_params.json)
    python scripts/tune_mf_on_validation.py   # Config F params (results/tuned_params_mf.json)
    python scripts/run_phase2.py

Same protocol as the midterm: official split of data_v1 (seed 42), the fixed 2,000 test users,
k = 10, with and without the suitability filter (tolerance 0). Parameters come only from the
validation-tuned JSON files; R_test is used once, here.

Writes results/phase2/: configs_unfiltered.csv, configs_suitability.csv, paired_differences.csv.
The midterm tables in results/tables/ are left untouched.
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
from src.data_split.splits import SEED, make_cold_flags, split_per_user, validate_splits  # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.evaluation.paired import paired_bootstrap, per_user_metrics             # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from src.features.popularity import popularity_scores                             # noqa: E402
from evaluation import random_reference, run_configs, sample_test_users           # noqa: E402

K, N_SAMPLE, TOL = 10, 2000, 0
OUT = ROOT / "results" / "phase2"
COLS = ["config", "Precision@10", "Recall@10", "NDCG@10", "Coverage", "Novelty", "ColdRecall@10",
        "ILD@10", "_users_scored", "_users_with_cold"]


def main():
    t0 = time.time()
    P1 = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]
    PF = json.load(open(ROOT / "results" / "tuned_params_mf.json"))["params"]
    print(f"Phase 1 params {P1}\nConfig F params {PF}")

    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, R_val, R_test = split_per_user(R, cold, seed=SEED)
    assert all(validate_splits(R, R_train, R_val, R_test, cold).values()), "split failed validation"
    F = build_feature_matrix(d["fund_attributes"])
    allowed = suitability_mask(d["risk_level"], d["fund_risk"], tolerance=TOL)
    idx = sample_test_users(R.shape[0], N_SAMPLE, seed=SEED)

    scores = {
        "A popularity":            popularity_scores(R_train),
        "C item-CF IUF adj":       build_scores("C", R_train, F=F, cold_flags=cold, params=P1),
        "D CBF only":              build_scores("D", R_train, F=F, cold_flags=cold, params=P1),
        "Dt CBF tuned":            build_scores("Dt", R_train, fund_attributes=d["fund_attributes"]),
        "E hybrid (Phase 1)":      build_scores("E", R_train, F=F, cold_flags=cold, params=P1),
        "F MF + mapping":          build_scores("F", R_train, F=F, params=PF),
    }
    ablations = {   # what each piece of F contributes
        "-- F without mapping":    _no_mapping(R_train, PF),
        "-- F kNN mapping":        build_scores("F", R_train, F=F, params={**PF, "map_method": "knn"}),
        "-- F per-fund alpha K=100": build_scores("F", R_train, F=F, params={**PF, "mf_K": 100}),
        "-- random":               random_reference(R.shape, seed=SEED).astype(np.float32),
    }
    allc = {**scores, **ablations}
    print(f"scores built in {time.time() - t0:.0f}s; evaluating {len(idx)} test users, k={K}")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, allow in (("unfiltered", None), ("suitability", allowed)):
        res = run_configs(allc, R_train, R_test, cold, idx, F=F, k=K, allowed=allow)
        _write(res["rows"], OUT / f"configs_{name}.csv")
        print(f"\n=== test set, {name} ===")
        for r in res["rows"]:
            print(f"  {r['config']:<28} NDCG {r['NDCG@10']:.4f}  P {r['Precision@10']:.4f}  "
                  f"Cov {r['Coverage']:.3f}  ColdR {r['ColdRecall@10']:.4f}")

    pairs = [("F", "E"), ("F", "Dt"), ("F", "D"), ("F", "C"), ("F", "A"), ("E", "D"), ("Dt", "D")]
    key = {"A": "A popularity", "C": "C item-CF IUF adj", "D": "D CBF only", "Dt": "Dt CBF tuned",
           "E": "E hybrid (Phase 1)", "F": "F MF + mapping"}
    rows = []
    print("\n=== paired bootstrap (2,000 resamples), test set ===")
    for filt in (False, True):
        pu = {c: per_user_metrics(scores[key[c]][idx], R_train[idx], R_test[idx], k=K,
                                  allowed=allowed[idx] if filt else None, cold_flags=cold)
              for c in key}
        for comp, metric, diff, lo, hi, sig in paired_bootstrap(pu, pairs):
            rows.append({"filter": "suitability" if filt else "unfiltered", "comparison": comp,
                         "metric": metric, "mean_diff": diff, "ci_low": lo, "ci_high": hi,
                         "excludes_zero": sig})
            print(f"  {'filtered  ' if filt else 'unfiltered'} {comp:<6} {metric:<14} "
                  f"{diff:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {'resolved' if sig else 'NOT resolved'}")
    _write(rows, OUT / "paired_differences.csv", fmt="{:.6f}")
    print(f"\nwrote {OUT} | {time.time() - t0:.0f}s")


def _no_mapping(R_train, PF):
    """F with the mapping switched off: plain MF, so cold funds have a zero vector (unscorable)."""
    from src.engines.mf import als_implicit
    U, V = als_implicit(R_train, factors=PF["mf_factors"], reg=PF["mf_reg"], alpha=PF["mf_alpha"],
                        iters=PF["mf_iters"], seed=42)
    S = U @ V.T
    return (S - S.min()).astype(np.float32)


def _write(rows, path, fmt="{:.6f}"):
    cols = [c for c in COLS if c in rows[0]] if "config" in rows[0] else list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (fmt.format(v) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
