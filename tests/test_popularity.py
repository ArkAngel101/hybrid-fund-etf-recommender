import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from features.popularity import popularity_scores

# toy: 3 users x 5 funds
R = np.array([[3, 0, 1, 0, 0],
              [2, 1, 0, 0, 0],
              [0, 3, 0, 0, 1]], dtype=np.float32)

def test_shape_and_dtype():
    S = popularity_scores(R)
    assert S.shape == R.shape and S.dtype == np.float32

def test_counts_users_per_fund():
    assert popularity_scores(R)[0].tolist() == [2, 2, 1, 0, 1]

def test_weighted_option():
    assert popularity_scores(R, weighted=True)[0].tolist() == [5, 4, 1, 0, 1]

def test_same_for_every_user():
    S = popularity_scores(R)
    assert (S == S[0]).all()

def test_no_masking_in_engine():
    # contract: engines score ALL funds; held funds are masked later in top-K
    assert np.isfinite(popularity_scores(R)).all()

def test_cold_fund_scores_zero():
    assert popularity_scores(R)[:, 3].sum() == 0   # fund 3 has no training interactions

def test_writable_copy():
    S = popularity_scores(R)
    S[0, 0] = -1                                   # top-K step may mask in place
    assert popularity_scores(R)[1, 0] == 2

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
