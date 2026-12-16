"""One entry point per configuration, and a callable for sensitivity sweeps (owner: Bijay).

    scores = build_scores("C", R_train, F=F, cold_flags=cold, params={"k": 50})
    fn = score_builder("E", "min_interactions", R_train, F=F, cold_flags=cold, k=50)
    sweep("min_interactions", [3, 5, 7, 9], fn, R_train, R_val, cold)     # evaluation.breakdowns.sweep

Configs (docs/evaluation_plan.md): B item-CF plain cosine, C item-CF adjusted cosine + IUF,
D CBF only, Dt (Phase 2) tuned CBF (engines/cbf_tuned.py, needs fund_attributes), E hybrid, F (Phase 2) MF with attribute-to-factor mapping for cold funds (engines/mf.py). Config A is the popularity baseline in src/features/popularity.py.
All return (n_users, n_funds) float32, non-negative; a fund the engine cannot score gets 0,
except F, which gives -inf to a cold fund with missing features so top_k never recommends it.
The suitability filter is applied at the top-K step, not here: build the mask with
suitability.suitability_mask(risk_level, fund_risk, tolerance) and pass it as `allowed`.
"""
import numpy as np

from .cbf import cbf_scores, user_profiles
from .cbf_tuned import tuned_cbf_scores
from .cf import item_cf_scores, item_similarity, iuf_weights
from .hybrid import hybrid_scores
from .mf import mf_map_scores

DEFAULTS = {"k": 50, "shrinkage": 50, "min_interactions": 5, "cbf_weight": 0.5,
            "n_candidates": 100, "decay": 0.9, "hybrid_cf": "C", "center": "all",
            # Config F (Phase 2); tuned values come from results/tuned_params_mf.json
            "mf_factors": 32, "mf_alpha": 10.0, "mf_reg": 100.0, "mf_iters": 15,
            "map_method": "linear", "map_reg": 0.0, "map_k": 20, "mf_K": 0}


def build_scores(config, R_train, F=None, cold_flags=None, params=None, recency=None,
                 fund_attributes=None):
    """Score matrix for config B, C, D, Dt, E or F. `params` overrides DEFAULTS.

    Dt builds its own (re-weighted) feature matrix, so it needs `fund_attributes`; its settings
    are cbf_tuned.TUNED_PARAMS unless params has a "cbf_tuned" dict.

    hybrid_cf ("B" or "C") picks which CF scores feed the hybrid in config E.
    center ("all" or "observed") is the adjusted-cosine centering used by config C; "observed" is
    the textbook version kept for the comparison in the report.
    """
    p = {**DEFAULTS, **(params or {})}
    R = np.asarray(R_train, dtype=np.float32)
    if config in ("B", "C"):
        return _cf(config, R, p)
    if config == "Dt":
        if fund_attributes is None:
            raise ValueError("config Dt needs fund_attributes")
        return tuned_cbf_scores(R, fund_attributes, p.get("cbf_tuned"))
    if F is None:
        raise ValueError(f"config {config} needs the fund feature matrix F")
    if config == "F":
        return mf_map_scores(R, F, factors=p["mf_factors"], reg=p["mf_reg"], alpha=p["mf_alpha"],
                             iters=p["mf_iters"], map_method=p["map_method"], map_reg=p["map_reg"],
                             map_k=p["map_k"], K=p["mf_K"])
    cbf = cbf_scores(user_profiles(R, F, decay=p["decay"], recency=recency), F)
    if config == "D":
        return cbf
    if config == "E":
        return hybrid_scores(R, _cf(p["hybrid_cf"], R, p), cbf, min_interactions=p["min_interactions"],
                             n_candidates=p["n_candidates"], cold_flags=cold_flags,
                             cbf_weight=p["cbf_weight"])
    raise ValueError(f"unknown config {config!r}; expected B, C, D, Dt, E or F")


def _cf(config, R, p):
    if config == "B":
        return item_cf_scores(R, item_similarity(R, adjusted=False), k=p["k"])
    if config == "C":
        return item_cf_scores(R, item_similarity(R, adjusted=True, shrinkage=p["shrinkage"], center=p["center"]),
                              k=p["k"], fund_weights=iuf_weights(R))
    raise ValueError(f"unknown CF config {config!r}; expected B or C")


def score_builder(config, param_name, R_train, F=None, cold_flags=None, recency=None, **fixed):
    """Callable value -> score matrix with `param_name` set to value, everything else fixed.

    This is the `build_scores_fn` that evaluation.breakdowns.sweep expects.
    """
    return lambda value: build_scores(config, R_train, F=F, cold_flags=cold_flags,
                                      params={**fixed, param_name: value}, recency=recency)
