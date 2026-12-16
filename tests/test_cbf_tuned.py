"""Tests for src/engines/cbf_tuned.py (tuned CBF, owner: Guanglei; integrated by Bijay).

Run from the repo root:  python tests/test_cbf_tuned.py   (or: python -m pytest tests)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engines.cbf_tuned import (PROFILES, SIMILARITIES, TUNED_PARAMS, WEIGHTS,   # noqa: E402
                                   profiles, similarity_scores, tuned_cbf_scores,
                                   tuned_feature_matrix)
from src.engines.pipeline import build_scores                                     # noqa: E402


def toy_attributes(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return {"asset_class": rng.integers(0, 3, n), "category": rng.integers(0, 4, n),
            "region": rng.integers(0, 2, n), "vehicle": rng.integers(0, 2, n),
            "risk_level": rng.integers(1, 6, n), "expense_ratio": rng.uniform(0.0005, 0.01, n),
            "is_index_fund": rng.integers(0, 2, n)}


def toy_R(n_users=6, n_funds=12, seed=1):
    rng = np.random.default_rng(seed)
    R = (rng.random((n_users, n_funds)) < 0.3) * rng.integers(1, 4, (n_users, n_funds))
    R[0] = 0                                     # a user with no history
    return R.astype(np.float32)


def test_every_grid_setting_runs():
    fa, R = toy_attributes(), toy_R()
    for w in WEIGHTS:
        for p in PROFILES:
            for s in SIMILARITIES:
                S = tuned_cbf_scores(R, fa, {"weights": w, "profile": p, "similarity": s})
                assert S.shape == R.shape and S.dtype == np.float32
                assert np.isfinite(S).all() and (S >= -1e-6).all()


def test_uniform_profile_is_plain_mean():
    fa, R = toy_attributes(), toy_R()
    F = tuned_feature_matrix(fa, "default")
    P = profiles(R, F, "uniform")
    u = 1
    held = R[u] > 0
    assert np.allclose(P[u], F[held].mean(axis=0), atol=1e-6)
    assert np.allclose(P[0], 0)                  # empty history -> zero profile


def test_category_up_changes_features():
    fa = toy_attributes()
    assert not np.allclose(tuned_feature_matrix(fa, "default"), tuned_feature_matrix(fa, "category_up"))


def test_pipeline_dt_matches_module_and_needs_attributes():
    fa, R = toy_attributes(), toy_R()
    assert np.allclose(build_scores("Dt", R, fund_attributes=fa), tuned_cbf_scores(R, fa, TUNED_PARAMS))
    try:
        build_scores("Dt", R)
    except ValueError:
        pass
    else:
        raise AssertionError("Dt without fund_attributes should raise")


def test_bad_similarity_raises():
    try:
        similarity_scores(np.zeros((1, 2)), np.zeros((3, 2)), "jaccard")
    except ValueError:
        return
    raise AssertionError("unknown similarity should raise")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
