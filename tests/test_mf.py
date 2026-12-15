"""Toy-array tests for src/engines/mf.py (owner: Bijay).

Run from the repo root:  python tests/test_mf.py   (or: python -m pytest tests)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.engines.mf import (als_implicit, blend_weights, fit_mapping, mf_map_scores,  # noqa: E402
                           valid_features)
from src.evaluation.metrics import top_k                                             # noqa: E402
from test_engines import toy_clusters                                                # noqa: E402


def test_als_shapes_and_zero_rows():
    R, *_ = toy_clusters()
    U, V = als_implicit(R, factors=4, reg=1.0, alpha=5.0, iters=5)
    assert U.shape == (R.shape[0], 4) and V.shape == (R.shape[1], 4)
    unseen = (R > 0).sum(axis=0) == 0
    assert unseen.any() and np.allclose(V[unseen], 0)          # cold funds get no MF vector


def test_als_recovers_clusters_on_warm_funds():
    R, F, user_c, fund_c, cold = toy_clusters()
    U, V = als_implicit(R, factors=4, reg=1.0, alpha=5.0, iters=10)
    S = U @ V.T
    S[:, cold] = -np.inf
    best = S.argmax(axis=1)
    assert (fund_c[best] == user_c).mean() > 0.9


def test_linear_mapping_is_exact_when_factors_are_linear_in_features():
    rng = np.random.default_rng(1)
    F = rng.random((40, 5))
    W = rng.normal(size=(5, 3))
    V = F @ W + 0.5
    warm = np.ones(40, dtype=bool)
    warm[:5] = False
    Vm = fit_mapping(F, V, warm, method="linear", reg=0.0)
    assert np.allclose(Vm, V, atol=1e-8)                         # including the 5 unseen rows


def test_knn_mapping_excludes_self_and_averages_neighbours():
    F = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0.01]], dtype=float)
    V = np.array([[1.0], [3.0], [10.0], [20.0], [0.0]])
    warm = np.array([True, True, True, True, False])
    Vm = fit_mapping(F, V, warm, method="knn", k=1)
    assert np.isclose(Vm[0, 0], 3.0) and np.isclose(Vm[1, 0], 1.0)   # neighbour, not itself
    assert Vm[4, 0] in (1.0, 3.0)                                      # cold fund -> a warm twin


def test_blend_weights():
    R = np.zeros((5, 3))
    R[:, 0] = 1
    R[:2, 1] = 1
    assert np.allclose(blend_weights(R, 4), [1.0, 0.5, 0.0])
    assert np.allclose(blend_weights(R, 0), [1.0, 1.0, 0.0])


def test_full_method_ranks_cold_funds_by_cluster():
    R, F, user_c, fund_c, cold = toy_clusters()
    S = mf_map_scores(R, F, factors=4, reg=1.0, alpha=5.0, iters=10, map_reg=0.0)
    assert S.shape == R.shape and S.dtype == np.float32 and S.min() >= 0
    assert np.isfinite(S).all()
    cold_idx = np.flatnonzero(cold)
    best_cold = cold_idx[S[:, cold_idx].argmax(axis=1)]
    assert (fund_c[best_cold] == user_c).mean() > 0.9           # the right cold fund per cluster


def test_valid_features_flags_nan_and_all_zero_rows():
    F = np.array([[1.0, 0.0], [np.nan, 1.0], [0.0, 0.0], [0.2, 0.3]])
    assert valid_features(F).tolist() == [True, False, False, True]


def test_cold_fund_with_missing_features_is_excluded_not_placeholdered():
    R, F, user_c, fund_c, cold = toy_clusters()
    F = F.astype(np.float64).copy()
    c0, c1 = np.flatnonzero(cold)[:2]
    F[c0, 0] = np.nan                                  # cold fund, missing attribute
    F[c1] = 0.0                                        # cold fund, every attribute unknown
    w = np.flatnonzero(~cold)[0]
    F[w, 1] = np.nan                                   # warm fund, missing attribute
    S, parts = mf_map_scores(R, F, factors=4, reg=1.0, alpha=5.0, iters=10, map_reg=0.0,
                             return_parts=True)
    assert np.isneginf(S[:, [c0, c1]]).all()
    assert parts["excluded"].sum() == 2
    keep = np.ones(R.shape[1], dtype=bool)
    keep[[c0, c1]] = False
    assert np.isfinite(S[:, keep]).all() and S[:, keep].min() >= 0
    assert parts["alpha"][w] == 1.0                    # warm fund keeps its MF vector
    assert np.isfinite(parts["V_map"]).all()           # mapping fitted without NaNs
    tk = top_k(S, R, k=10)
    assert not np.isin(tk, [c0, c1]).any()             # never recommended


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok  ", fn.__name__)
    print(f"{len(fns)} tests passed")
