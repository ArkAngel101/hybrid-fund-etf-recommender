"""Phase 2 first look: MF + attribute-to-factor mapping vs the Phase 1 engines, VALIDATION only.

    python scripts/phase2_explore_mf.py

R_test is never used. Suitability filter on (tolerance 0), same 2,000 sampled users and k = 10 as
the midterm. Prints a table; nothing is written to results/ yet (exploration, not final numbers).
"""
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
from src.engines.mf import mf_map_scores                                          # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from evaluation import evaluate_one, sample_test_users                            # noqa: E402

K_EVAL, TOL = 10, 0


def main():
    t0 = time.time()
    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, R_val, _ = split_per_user(R, cold, seed=SEED)
    F = build_feature_matrix(d["fund_attributes"])
    allowed = suitability_mask(d["risk_level"], d["fund_risk"], tolerance=TOL)
    idx = sample_test_users(R.shape[0], 2000, seed=SEED)
    P = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]
    print(f"R{R.shape} F{F.shape} | warm funds {(~cold).sum()} cold {cold.sum()} | {time.time() - t0:.1f}s")

    def ev(name, S):
        r = evaluate_one(name, S[idx], R_train[idx], R_val[idx], cold_flags=cold, F=F,
                         k=K_EVAL, allowed=allowed[idx])
        print(f"  {name:<44} NDCG {r['NDCG@10']:.4f}  P {r['Precision@10']:.4f}  "
              f"Cov {r['Coverage']:.3f}  ColdR {r['ColdRecall@10']:.4f}", flush=True)
        return r

    print("\n--- Phase 1 engines (tuned params), validation, suitability on ---")
    for c, n in [("C", "C item-CF IUF adj"), ("D", "D CBF only"), ("E", "E hybrid (Phase 1)")]:
        ev(n, build_scores(c, R_train, F=F, cold_flags=cold, params=P))

    print("\n--- MF + mapping, validation, suitability on ---")
    # Region found by a coarser sweep: ALS needs strong regularisation here (reg 50-200);
    # reg <= 1 overfits and NDCG falls as factors grow. map_reg = 0 (bias-only ridge) was best.
    settings = [(16, 2.0, 50.0), (32, 5.0, 50.0), (32, 10.0, 100.0), (32, 20.0, 200.0),
                (32, 40.0, 200.0), (64, 10.0, 100.0)]
    for f, a, reg in settings:
        for K in (0, 100):
            t = time.time()
            S = mf_map_scores(R_train, F, factors=f, alpha=a, reg=reg, iters=15,
                              map_method="linear", map_reg=0.0, K=K)
            ev(f"MF+map f={f} a={a:g} reg={reg:g} K={K} ({time.time() - t:.0f}s)", S)
    S = mf_map_scores(R_train, F, factors=32, alpha=10.0, reg=100.0, iters=15, map_method="knn")
    ev("MF+map kNN f=32 a=10 reg=100", S)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
