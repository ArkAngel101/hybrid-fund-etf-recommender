import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from features.fund_features import build_feature_matrix

# toy: 4 funds, hand-checkable
FA = {
    "fund_id":       np.array([0, 1, 2, 3]),
    "fund_name":     np.array(["A", "B", "C", "D"]),
    "vehicle":       np.array(["ETF", "ETF", "mutual fund", "ETF"]),
    "asset_class":   np.array(["equity", "equity", "bond", "equity"]),
    "category":      np.array(["large cap", "large cap", "govt", "small cap"]),
    "region":        np.array(["US", "US", "US", "EM"]),
    "expense_ratio": np.array([0.03, 0.03, 0.9, 1.9]),
    "risk_level":    np.array([3, 3, 1, 5]),
    "is_index_fund": np.array([True, True, False, False]),
}

def test_shape_dtype():
    F, names = build_feature_matrix(FA, return_names=True)
    # 2 vehicle + 2 asset_class + 3 category + 2 region + risk + expense + index = 12
    assert F.shape == (4, 12) and F.dtype == np.float32 and len(names) == 12

def test_unit_rows():
    assert np.allclose(np.linalg.norm(build_feature_matrix(FA), axis=1), 1, atol=1e-6)

def test_identical_funds_have_cosine_one():
    F = build_feature_matrix(FA)
    assert np.isclose(F[0] @ F[1], 1.0, atol=1e-6)

def test_similar_beats_dissimilar():
    F = build_feature_matrix(FA)
    assert F[0] @ F[3] > F[0] @ F[2]   # same asset class beats bond fund

def test_ignores_ids_and_names():
    FA2 = dict(FA, fund_id=np.array([9, 8, 7, 6]), fund_name=np.array(["x", "y", "z", "w"]))
    assert np.allclose(build_feature_matrix(FA), build_feature_matrix(FA2))

def test_weights_change_similarity():
    base = build_feature_matrix(FA)
    no_region = build_feature_matrix(FA, weights={"region": 0.0})
    assert no_region[0] @ no_region[3] > base[0] @ base[3]   # region was the mismatch

def test_list_of_dicts_input():
    rows = [{k: v[i] for k, v in FA.items()} for i in range(4)]
    assert np.allclose(build_feature_matrix(rows), build_feature_matrix(FA))

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
