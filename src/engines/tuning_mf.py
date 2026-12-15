"""Validation-only tuning for Config F, MF + attribute-to-factor mapping (owner: Bijay).

Shared by scripts/tune_mf_on_validation.py and the Phase 2 notebook, so both pick the same setting.

Selection rule, fixed before the grid is run:
    maximise NDCG@10 on validation, subject to
      (1) cold-fund recall@10 >= cold_target (Config D, CBF only, on the same validation users), and
      (2) catalogue coverage >= coverage_floor.
If no setting meets both, the best setting meeting (1) is taken and fallback_used is True.
"""
import itertools

import numpy as np

from .mf import als_implicit, fit_mapping, valid_features

GRID = {"mf_factors": [16, 32, 64], "mf_alpha": [10.0, 20.0, 40.0, 80.0],
        "mf_reg": [100.0, 200.0, 400.0], "map_reg": [0.0, 0.1]}
COVERAGE_FLOOR = 0.40
ITERS = 15


def tune_mf(R_train, F, evaluate, cold_target, grid=None, coverage_floor=COVERAGE_FLOOR,
            iters=ITERS, seed=42, verbose=False):
    """Grid search for Config F. `evaluate(scores) -> dict` must return the runner's metric row
    (NDCG@10, Precision@10, Coverage, ColdRecall@10) on the VALIDATION split.

    Returns {"params": {...}, "best": row, "rows": [...], "fallback_used": bool}. `params` can be
    passed straight to pipeline.build_scores("F", ...).
    """
    grid = {**GRID, **(grid or {})}
    R = np.asarray(R_train)
    warm = (R > 0).sum(axis=0) > 0
    ok = valid_features(F)
    rows = []
    for f, a, reg in itertools.product(grid["mf_factors"], grid["mf_alpha"], grid["mf_reg"]):
        U, V = als_implicit(R, factors=f, reg=reg, alpha=a, iters=iters, seed=seed)
        for mreg in grid["map_reg"]:
            V_map = fit_mapping(F, V, warm & ok, method="linear", reg=mreg)
            S = U @ np.where(warm[:, None], V, V_map).T          # K = 0, as in mf_map_scores
            r = evaluate((S - S.min()).astype(np.float32))
            row = {"mf_factors": f, "mf_alpha": a, "mf_reg": reg, "map_reg": mreg,
                   "ndcg10_val": r["NDCG@10"], "precision10_val": r["Precision@10"],
                   "coverage_val": r["Coverage"], "cold_recall10_val": r["ColdRecall@10"]}
            row["meets_cold"] = row["cold_recall10_val"] >= cold_target
            row["meets_coverage"] = row["coverage_val"] >= coverage_floor
            rows.append(row)
            if verbose:
                print(f"  f={f:<3} a={a:<5g} reg={reg:<5g} map_reg={mreg:<4g} NDCG {r['NDCG@10']:.4f} "
                      f"Cov {r['Coverage']:.3f} ColdR {r['ColdRecall@10']:.4f}"
                      f"{'  <- meets both' if row['meets_cold'] and row['meets_coverage'] else ''}",
                      flush=True)
    both = [r for r in rows if r["meets_cold"] and r["meets_coverage"]]
    pool = both or [r for r in rows if r["meets_cold"]] or rows
    best = max(pool, key=lambda r: r["ndcg10_val"])
    params = {k: best[k] for k in GRID}
    params.update({"mf_iters": iters, "map_method": "linear", "mf_K": 0})
    return {"params": params, "best": best, "rows": rows, "fallback_used": not both}
