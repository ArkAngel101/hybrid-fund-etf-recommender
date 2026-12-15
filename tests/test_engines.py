"""Toy-array tests for src/engines (owner: Bijay).

Run from the repo root:  python tests/test_engines.py   (or: python -m pytest tests)
No dependencies beyond numpy.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engines.cbf import cbf_scores, user_profiles                      # noqa: E402
from src.engines.cf import (item_cf_scores, item_similarity, iuf_weights,   # noqa: E402
                            top_k_neighbors, user_cf_scores)
from src.engines.hybrid import hybrid_scores                                # noqa: E402
from src.engines.pipeline import build_scores, score_builder                # noqa: E402
from src.engines.suitability import suitability_mask, top_k                 # noqa: E402
from src.engines.tuning import cold_fund_recall_at_k, ndcg_at_k, tune                              # noqa: E402


def toy_clusters(n_users=120, n_funds=30, n_clusters=3, seed=0):
    """Planted clusters: each cluster likes its own block of funds.

    The last fund of every block is a cold-start fund (nobody holds it)."""
    rng = np.random.default_rng(seed)
    per = n_funds // n_clusters
    user_c = rng.integers(0, n_clusters, n_users)
    fund_c = np.minimum(np.arange(n_funds) // per, n_clusters - 1)
    cold = np.zeros(n_funds, dtype=bool)
    cold[[(c + 1) * per - 1 for c in range(n_clusters)]] = True
    R = np.zeros((n_users, n_funds), dtype=np.float32)
    for u in range(n_users):
        liked = np.where(fund_c == user_c[u])[0]
        liked = liked[~cold[liked]]
        pick = rng.choice(liked, size=min(6, len(liked)), replace=False)
        R[u, pick] = rng.choice([1.0, 0.7, 0.4], size=len(pick))
    F = np.eye(n_clusters, dtype=np.float32)[fund_c] + 0.05 * rng.random((n_funds, n_clusters)).astype(np.float32)
    return R, F, user_c, fund_c, cold


def test_plain_cosine_matches_hand_computation():
    R = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.float32)
    sim = item_similarity(R, adjusted=False)
    # funds 0 and 1 co-held by users 0 and 3: dot=2, |c0|=sqrt(3), |c1|=sqrt(3) -> 2/3
    assert np.isclose(sim[0, 1], 2 / 3)
    assert np.isclose(sim[0, 2], 1 / np.sqrt(6))          # dot=1 (user 1), |c0|=sqrt(3), |c2|=sqrt(2)
    assert np.allclose(np.diag(sim), 0)


def test_similarity_symmetric_and_bounded():
    R, *_ = toy_clusters()
    for adjusted in (False, True):
        sim = item_similarity(R, adjusted=adjusted)
        assert sim.shape == (30, 30) and sim.dtype == np.float32
        assert np.allclose(sim, sim.T, atol=1e-6)
        assert sim.max() <= 1 + 1e-5 and sim.min() >= -1 - 1e-5


def test_shrinkage_reduces_similarity():
    R, *_ = toy_clusters()
    a, b = item_similarity(R, adjusted=False), item_similarity(R, adjusted=False, shrinkage=10)
    assert np.all(np.abs(b) <= np.abs(a) + 1e-7) and b.sum() < a.sum()


def test_adjusted_cosine_observed_centering_constant_user_rows_vanish():
    R = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.float32)       # all-equal scores -> centered to 0
    assert np.allclose(item_similarity(R, adjusted=True, center="observed"), 0)


def test_adjusted_cosine_all_centering_keeps_cooccurrence_signal():
    # two groups of users: funds 0,1 are held together, funds 2,3 are held together
    R = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.float32)
    sim = item_similarity(R, adjusted=True)                      # default center="all"
    assert np.isclose(sim[0, 1], 1.0) and np.isclose(sim[2, 3], 1.0)   # held together -> identical
    assert np.isclose(sim[0, 2], -1.0)                           # never together -> opposite
    # the textbook "observed" centering throws this away: every user's touched scores are equal
    assert np.allclose(item_similarity(R, adjusted=True, center="observed"), 0)
    # hand check on an uneven matrix
    R2 = np.array([[1, .4, 0], [0, 1, .7], [.7, 0, 1]], dtype=np.float32)
    X = R2 - R2.mean(axis=1, keepdims=True)
    want = (X[:, 0] @ X[:, 1]) / (np.linalg.norm(X[:, 0]) * np.linalg.norm(X[:, 1]))
    assert np.isclose(item_similarity(R2, adjusted=True)[0, 1], want, atol=1e-6)
    try:
        item_similarity(R2, adjusted=True, center="bogus")
    except ValueError:
        return
    raise AssertionError("bad center should raise")


def test_pipeline_center_option_changes_config_c_only():
    R, F, user_c, fund_c, cold = toy_clusters()
    a = build_scores("C", R, params={"k": 5})
    b = build_scores("C", R, params={"k": 5, "center": "observed"})
    assert not np.allclose(a, b)
    assert np.allclose(build_scores("B", R, params={"k": 5}), build_scores("B", R, params={"k": 5, "center": "observed"}))


def test_iuf_downweights_popular_funds():
    R = np.array([[1, 1, 0], [1, 0, 0], [1, 0, 1], [1, 0, 0]], dtype=np.float32)
    w = iuf_weights(R)
    assert w[0] < w[1] and np.isclose(w[0], 0.0) and np.isclose(w[1], np.log(4))


def test_top_k_neighbors_keeps_at_most_k_positive():
    R, *_ = toy_clusters()
    S = top_k_neighbors(item_similarity(R, adjusted=False), k=4)
    assert (S > 0).sum(axis=0).max() <= 4 and S.min() >= 0


def test_item_cf_scores_cold_funds_zero_and_clusters_recovered():
    R, F, user_c, fund_c, cold = toy_clusters()
    sim = item_similarity(R, adjusted=False)
    s = item_cf_scores(R, sim, k=5)
    assert s.shape == R.shape and s.dtype == np.float32
    assert np.all(s[:, cold] == 0)
    warm = ~cold
    own = np.array([s[u, warm & (fund_c == user_c[u])].mean() for u in range(len(R))])
    other = np.array([s[u, warm & (fund_c != user_c[u])].mean() for u in range(len(R))])
    assert own.mean() > 5 * max(other.mean(), 1e-6)


def test_user_cf_respects_risk_groups():
    R = np.array([[1, .4, 0, 0], [1, .4, .7, 0], [0, 0, 1, .4], [1, .4, 0, .7]], dtype=np.float32)
    risk = np.array([1, 1, 2, 2])
    s = user_cf_scores(R, risk, k=2, chunk_size=2)
    # user 0's only same-risk neighbor is user 1, so fund 3 (held only by users 2, 3) gets no support
    assert s[0, 3] == 0 and s[0, 2] > 0
    # chunking must not change the answer
    assert np.allclose(s, user_cf_scores(R, risk, k=2, chunk_size=4))


def test_cbf_profile_and_cold_fund_scoring():
    R, F, user_c, fund_c, cold = toy_clusters()
    s = cbf_scores(user_profiles(R, F), F)
    assert s.shape == R.shape and s.dtype == np.float32
    assert np.all(s[:, cold] != 0)                       # cold funds are scorable from F alone
    cold_idx = np.where(cold)[0]
    best_cold = fund_c[cold_idx[np.argmax(s[:, cold], axis=1)]]
    assert (best_cold == user_c).mean() > 0.95           # best cold fund is in the user's own cluster


def test_profile_decay_weights_strongest_first():
    R = np.array([[1.0, 0.4, 0.0]], dtype=np.float32)
    F = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    p = user_profiles(R, F, decay=0.5)[0]
    # weights: 1.0*1 and 0.4*0.5 -> (1*[1,0] + 0.2*[0,1]) / 1.2
    assert np.allclose(p, np.array([1.0, 0.2]) / 1.2, atol=1e-6)
    assert np.all(user_profiles(np.zeros((1, 3), dtype=np.float32), F) == 0)


def test_profile_recency_overrides_strength_rank():
    R = np.array([[1.0, 0.4]], dtype=np.float32)
    F = np.array([[1, 0], [0, 1]], dtype=np.float32)
    rec = np.array([[1.0, 2.0]])                          # fund 1 is more recent
    p = user_profiles(R, F, decay=0.5, recency=rec)[0]
    assert np.allclose(p, np.array([1.0 * 0.5, 0.4]) / 0.9, atol=1e-6)


def _hybrid_fixture():
    R, F, user_c, fund_c, cold = toy_clusters()
    R = R.copy()
    R[0, :] = 0
    R[0, 0] = 1.0                                         # user 0 has 1 interaction -> cold user
    cf = item_cf_scores(R, item_similarity(R, adjusted=False), k=5)
    cb = cbf_scores(user_profiles(R, F), F)
    return R, cold, cf, cb


def test_hybrid_switches_cold_users_and_funds():
    R, cold, cf, cb = _hybrid_fixture()
    h = hybrid_scores(R, cf, cb, min_interactions=3, n_candidates=5, cold_flags=cold)
    assert h.shape == R.shape and h.dtype == np.float32
    assert (h[0] > 0).all()                               # cold user: every fund scored ...
    assert np.array_equal(np.argsort(-h[0], kind="stable"), np.argsort(-cb[0], kind="stable"))  # ... by CBF order
    u = 1
    pool = h[u] > 0
    assert pool[cold].all()                               # cold funds always enter the pool
    warm_pool = pool & ~cold
    assert warm_pool.sum() == 5                           # cascade: exactly n_candidates CF candidates
    assert not (warm_pool & (R[u] > 0)).any()             # candidates are not-yet-held funds
    top_cf = np.argsort(-np.where((R[u] > 0) | cold, -np.inf, cf[u]))[:5]
    assert set(np.where(warm_pool)[0]) == set(top_cf)     # ... and are the top CF scores
    idx = np.where(pool)[0]                               # cbf_weight=1: pool ranked by CBF order
    assert np.array_equal(idx[np.argsort(-h[u][idx], kind="stable")], idx[np.argsort(-cb[u][idx], kind="stable")])


def test_hybrid_cbf_weight_blends_cf_signal():
    R, cold, cf, cb = _hybrid_fixture()
    u = 1
    cand_only = lambda h: np.where((h[u] > 0) & ~cold)[0]
    h_cf = hybrid_scores(R, cf, cb, min_interactions=3, n_candidates=8, cold_flags=cold, cbf_weight=0.0)
    idx = cand_only(h_cf)
    assert np.array_equal(idx[np.argsort(-h_cf[u][idx], kind="stable")],
                          idx[np.argsort(-cf[u][idx], kind="stable")])   # w=0: candidates in CF order
    h_mix = hybrid_scores(R, cf, cb, min_interactions=3, n_candidates=8, cold_flags=cold, cbf_weight=0.5)
    assert ((h_mix[u] > 0) == (h_cf[u] > 0)).all() and h_mix.min() >= 0
    assert h_mix[u][h_mix[u] > 0].min() >= 2 and h_mix[u].max() <= 3


def test_suitability_filter_and_held_masking():
    scores = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]], dtype=np.float32)
    R = np.array([[1, 0, 0, 0, 0]], dtype=np.float32)
    fund_risk = np.array([1, 3, 2, 1, 3])
    out = top_k(scores, R, np.array([2]), fund_risk, k=3)
    assert out.tolist() == [[2, 3, -1]]                   # fund 0 held; funds 1, 4 too risky
    out = top_k(scores, R, np.array([2]), fund_risk, k=3, tolerance=1)
    assert out.tolist() == [[1, 2, 3]]
    out = top_k(scores, R, np.array([2]), fund_risk, k=3, apply_suitability=False)
    assert out.tolist() == [[1, 2, 3]]
    ex = np.array([[0, 1, 0, 0, 0]], dtype=np.float32)
    assert top_k(scores, R, np.array([2]), fund_risk, k=2, apply_suitability=False, exclude=ex).tolist() == [[2, 3]]
    assert suitability_mask(np.array([1, 3]), fund_risk).tolist() == [
        [True, False, False, True, False], [True, True, True, True, True]]


def test_top_k_never_returns_blocked_funds_batched():
    R, F, user_c, fund_c, cold = toy_clusters()
    rng = np.random.default_rng(1)
    scores = rng.random(R.shape).astype(np.float32)
    ur = rng.integers(1, 4, len(R))
    fr = rng.integers(1, 4, R.shape[1])
    out = top_k(scores, R, ur, fr, k=5, batch_size=7)
    for u in range(len(R)):
        got = out[u][out[u] >= 0]
        assert (R[u, got] == 0).all() and (fr[got] <= ur[u]).all()
        assert len(set(got.tolist())) == len(got)
        assert np.all(np.diff(scores[u, got]) <= 1e-9)    # sorted best first


def test_ndcg_hand_computed():
    topk = np.array([[2, 0, 1]])
    held = np.array([[1, 0, 1]], dtype=np.float32)        # relevant: funds 0 and 2
    dcg = 1 / np.log2(2) + 1 / np.log2(3)
    idcg = 1 / np.log2(2) + 1 / np.log2(3)
    assert np.isclose(ndcg_at_k(topk, held, k=3), dcg / idcg)
    assert np.isclose(ndcg_at_k(np.array([[1, -1, -1]]), held, k=3), 0.0)


def test_tune_runs_on_validation_only_and_picks_from_grid():
    R, F, user_c, fund_c, cold = toy_clusters(n_users=150)
    rng = np.random.default_rng(2)
    R_train, R_val = R.copy(), np.zeros_like(R)
    for u in range(len(R)):                               # hold one interaction per user for validation
        j = rng.choice(np.where(R[u] > 0)[0])
        R_train[u, j], R_val[u, j] = 0, R[u, j]
    ur, fr = np.full(len(R), 3), np.full(R.shape[1], 1)
    grid = {"k": [3, 8], "shrinkage": [0, 5], "min_interactions": [2, 4], "cbf_weight": [0.0, 1.0]}
    res = tune(R_train, R_val, F, ur, fr, grid=grid, cold_flags=cold)
    assert res["best"]["k"] in grid["k"] and res["best"]["min_interactions"] in grid["min_interactions"]
    assert len(res["cf_table"]) == 4 and len(res["hybrid_table"]) == 4
    assert res["best"]["cbf_weight"] in grid["cbf_weight"]
    assert res["best"]["cf_metric"] > 0.2                 # planted clusters are recoverable


def test_cold_fund_recall_hand_computed():
    cold = np.array([False, False, True, True])
    held = np.array([[0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    topk = np.array([[2, 0, 1], [0, 1, 2], [2, 3, -1]])
    # user 0: cold relevant {2,3}, hit 2 -> 0.5; user 1: no cold relevant (skipped); user 2: relevant {3}, hit -> 1.0
    assert np.isclose(cold_fund_recall_at_k(topk, held, cold, k=3), 0.75)


def test_tune_cold_floor_forces_cold_start_coverage():
    R, F, user_c, fund_c, cold = toy_clusters(n_users=150)
    rng = np.random.default_rng(3)
    R_train, R_val = R.copy(), np.zeros_like(R)
    for u in range(len(R)):
        j = rng.choice(np.where(R[u] > 0)[0])
        R_train[u, j], R_val[u, j] = 0, R[u, j]
        R_val[u, np.where(cold & (fund_c == user_c[u]))[0]] = 1.0     # each user also likes a cold fund
    ur, fr = np.full(len(R), 3), np.full(R.shape[1], 1)
    grid = {"k": [5], "shrinkage": [0], "min_interactions": [3], "cbf_weight": [0.0, 0.5, 1.0]}
    free = tune(R_train, R_val, F, ur, fr, grid=grid, cold_flags=cold, cold_recall_floor=None)
    forced = tune(R_train, R_val, F, ur, fr, grid=grid, cold_flags=cold, cold_recall_floor=0.9)
    b = forced["best"]
    assert b["floor_met"] and b["hybrid_cold_recall"] >= b["cold_floor"] > 0
    assert all("cold_recall" in r for r in forced["hybrid_table"])
    assert "cold_recall" not in free["hybrid_table"][0]
    unreachable = tune(R_train, R_val, F, ur, fr, grid=grid, cold_flags=cold, cold_recall_floor=50.0)
    assert unreachable["best"]["floor_met"] is False                 # falls back to max cold recall
    top = max(unreachable["hybrid_table"], key=lambda r: r["cold_recall"])
    assert unreachable["best"]["hybrid_cold_recall"] == top["cold_recall"]


def test_pipeline_builds_every_config_and_builder_varies_param():
    R, F, user_c, fund_c, cold = toy_clusters()
    for cfg in "BCDE":
        s = build_scores(cfg, R, F=F, cold_flags=cold, params={"k": 5, "min_interactions": 3})
        assert s.shape == R.shape and s.dtype == np.float32 and s.min() >= 0, cfg
    assert np.allclose(build_scores("B", R, params={"k": 5}), item_cf_scores(R, item_similarity(R, adjusted=False), k=5))
    fn = score_builder("B", "k", R)
    assert not np.allclose(fn(2), fn(20)) and fn(5).shape == R.shape      # k really changes the scores
    fe = score_builder("E", "min_interactions", R, F=F, cold_flags=cold, k=5)
    assert fe(3).shape == R.shape
    for bad, kw in [("Z", {"F": F}), ("D", {})]:
        try:
            build_scores(bad, R, **kw)
        except ValueError:
            continue
        raise AssertionError(f"config {bad} should have raised")


def test_pipeline_config_f_matches_mf_engine():
    from src.engines.mf import mf_map_scores
    R, F, *_ = toy_clusters()
    params = {"mf_factors": 4, "mf_alpha": 5.0, "mf_reg": 1.0, "mf_iters": 5}
    S = build_scores("F", R, F=F, params=params)
    assert np.array_equal(S, mf_map_scores(R, F, factors=4, alpha=5.0, reg=1.0, iters=5, map_reg=0.0))
    try:
        build_scores("F", R)
    except ValueError:
        return
    raise AssertionError("config F without F should have raised")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok  ", fn.__name__)
    print(f"{len(fns)} tests passed")
