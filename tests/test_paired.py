"""Hand-computed checks for src/evaluation/paired.py (owner: Bijay). Run: python tests/test_paired.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import ndcg_at_k, precision_at_k, top_k    # noqa: E402
from src.evaluation.paired import paired_bootstrap, per_user_metrics   # noqa: E402


def toy():
    rng = np.random.default_rng(0)
    R_train = (rng.random((60, 25)) < 0.15).astype(np.float32)
    R_test = ((rng.random((60, 25)) < 0.15) & (R_train == 0)).astype(np.float32)
    return R_train, R_test, rng.random((60, 25)).astype(np.float32)


def test_per_user_means_match_the_shared_metrics():
    R_train, R_test, scores = toy()
    p, n = per_user_metrics(scores, R_train, R_test, k=10)
    tk = top_k(scores, R_train, k=10)
    ok = (R_test > 0).sum(axis=1) > 0
    assert np.isclose(n.mean(), ndcg_at_k(tk, R_test, k=10))
    assert np.isclose((precision_at_k(tk[ok], R_test[ok], k=10)), p.mean())


def test_hand_computed_single_user():
    R_train = np.zeros((1, 4), dtype=np.float32)
    R_test = np.array([[0, 1, 0, 1]], dtype=np.float32)
    scores = np.array([[0.4, 0.9, 0.1, 0.3]], dtype=np.float32)      # ranking: fund 1, 0, 3, 2
    p, n = per_user_metrics(scores, R_train, R_test, k=2)
    assert np.allclose(p, [0.5])                                       # one hit in the top 2
    assert np.allclose(n, [(1 / np.log2(2)) / (1 / np.log2(2) + 1 / np.log2(3))])


def test_users_without_heldout_items_are_dropped():
    R_train, R_test, scores = toy()
    R_test[:5] = 0
    p, n = per_user_metrics(scores, R_train, R_test, k=10)
    assert len(p) == int(((R_test > 0).sum(axis=1) > 0).sum()) < 60


def test_bootstrap_detects_a_real_gap_and_a_null_gap():
    rng = np.random.default_rng(1)
    base = rng.random(500)
    pu = {"hi": (base + 0.2, base + 0.2), "lo": (base, base), "same": (base + rng.normal(0, 0.01, 500),) * 2}
    rows = {r[0] + r[1]: r for r in paired_bootstrap(pu, [("hi", "lo"), ("same", "lo")], n_boot=500, seed=0)}
    assert rows["hi - loNDCG@10"][5] and abs(rows["hi - loNDCG@10"][2] - 0.2) < 1e-9
    assert not rows["same - loNDCG@10"][5]
    again = paired_bootstrap(pu, [("hi", "lo")], n_boot=500, seed=0)
    assert again[0][3:5] == paired_bootstrap(pu, [("hi", "lo")], n_boot=500, seed=0)[0][3:5]   # seeded


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok  ", fn.__name__)
    print(f"{len(fns)} tests passed")
