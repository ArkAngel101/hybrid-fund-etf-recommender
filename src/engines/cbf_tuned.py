"""Tuned content-based engine, Phase 2 Config D-tuned (owner: Guanglei; integrated by Bijay).

The search space and the locked setting come from Guanglei's validation grid
(notebooks/cbf_tuning_experiment.ipynb, results/cbf_tuning_results/). Selection rule: max
validation NDCG@10; the test set was not used to choose. The original Config D (engines/cbf.py,
default weights, decay 0.9 profile) is kept unchanged and still feeds the Phase 1 hybrid (Config E).

    S = tuned_cbf_scores(R_train, fund_attributes)              # locked params
    S = tuned_cbf_scores(R_train, fund_attributes, {"weights": "risk_up", ...})

Returns (n_users, n_funds) float32, non-negative. Suitability is applied at the top-K step.
"""
import numpy as np

from ..features.fund_features import build_feature_matrix
from .cbf import cbf_scores, user_profiles

# Feature-block weight variants (multipliers on fund_features.DEFAULT_WEIGHTS).
WEIGHTS = {
    "default": {},
    "equal_blocks": dict.fromkeys(["asset_class", "category", "risk_level", "region", "vehicle",
                                   "expense_ratio", "is_index_fund"], 1.0),
    "asset_class_up": {"asset_class": 2.0},
    "category_up": {"category": 2.0},
    "risk_up": {"risk_level": 2.0},
    "risk_down": {"risk_level": 0.25},
    "region_up": {"region": 1.5},
    "cost_up": {"expense_ratio": 1.5},
    "broad_content": {"asset_class": 2.0, "category": 0.5, "region": 1.0, "risk_level": 0.5},
}
# Profile variants: a float is the rank decay passed to cbf.user_profiles.
PROFILES = {"decay_0.9": 0.9, "decay_0.5": 0.5, "decay_0.7": 0.7, "interaction_weighted": 1.0,
            "uniform": None, "strong_weighting": None}
SIMILARITIES = ("cosine", "euclidean", "manhattan")

# Locked on validation (results/cbf_tuning_results/cbf_tuned_params.json).
TUNED_PARAMS = {"weights": "category_up", "profile": "uniform", "similarity": "cosine"}


def tuned_feature_matrix(fund_attributes, weights="category_up"):
    return build_feature_matrix(fund_attributes, weights=WEIGHTS[weights])


def profiles(R_train, F, profile):
    """User profiles. "uniform": plain mean of held funds; "strong_weighting": R**2-weighted mean."""
    R = np.asarray(R_train, dtype=np.float32)
    if PROFILES[profile] is not None:
        return user_profiles(R, F, decay=PROFILES[profile])
    W = (R > 0).astype(np.float32) if profile == "uniform" else R ** 2
    total = W.sum(axis=1, keepdims=True)
    P = W @ F
    return np.divide(P, total, out=np.zeros_like(P), where=total > 0).astype(np.float32)


def similarity_scores(P, F, similarity):
    if similarity == "cosine":
        return cbf_scores(P, F)
    if similarity == "euclidean":
        d2 = np.maximum((P * P).sum(1)[:, None] + (F * F).sum(1)[None, :] - 2 * (P @ F.T), 0)
        return (1 / (1 + np.sqrt(d2))).astype(np.float32)
    if similarity == "manhattan":
        out = np.empty((len(P), len(F)), dtype=np.float32)
        for s in range(0, len(P), 128):
            p = P[s:s + 128]
            out[s:s + len(p)] = 1 / (1 + np.abs(p[:, None, :] - F[None, :, :]).sum(2))
        return out
    raise ValueError(f"unknown similarity {similarity!r}; expected one of {SIMILARITIES}")


def tuned_cbf_scores(R_train, fund_attributes, params=None):
    p = {**TUNED_PARAMS, **(params or {})}
    F = tuned_feature_matrix(fund_attributes, p["weights"])
    return similarity_scores(profiles(R_train, F, p["profile"]), F, p["similarity"])
