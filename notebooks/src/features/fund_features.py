"""Fund feature matrix F (owner: Khushi).

Input : fund_attributes from load_data_v1()["fund_attributes"] (600 funds).
        Never uses the truth file.
Output: F, shape (n_funds, d), float32, rows L2-normalised (dot product = cosine).

Encoding
  vehicle, asset_class, category, region -> one-hot
  risk_level (1-5)                       -> ordinal, scaled to [0, 1]
  expense_ratio (percent, skewed)        -> log1p, then min-max to [0, 1]
  is_index_fund                          -> 0/1
  fund_id, fund_name                     -> not used (identifiers, no content)

Each block is multiplied by sqrt(weight), so a block's share of the cosine
similarity is proportional to its weight and the 21-column category block
cannot drown out the single-column features.
"""
import numpy as np

CATEGORICAL = ["vehicle", "asset_class", "category", "region"]
DEFAULT_WEIGHTS = {
    "asset_class": 1.0, "category": 1.0, "risk_level": 1.0,
    "region": 0.6, "vehicle": 0.4, "expense_ratio": 0.4, "is_index_fund": 0.4,
}


def _column(fund_attributes, name):
    """Get one column whether fund_attributes is a dict of arrays, a structured
    array, or a list of per-fund dicts."""
    fa = fund_attributes
    if isinstance(fa, dict):
        return np.asarray(fa[name])
    if isinstance(fa, np.ndarray) and fa.dtype.names:
        return np.asarray(fa[name])
    return np.asarray([row[name] for row in fa])


def _one_hot(values):
    levels = sorted(set(values.tolist()), key=str)          # stable column order
    idx = np.array([levels.index(v) for v in values.tolist()])
    out = np.zeros((len(values), len(levels)), dtype=np.float32)
    out[np.arange(len(values)), idx] = 1.0
    return out, [str(l) for l in levels]


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def build_feature_matrix(fund_attributes, weights=None, return_names=False):
    """Return F: (n_funds, d) float32 with unit-length rows."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)

    blocks, names = [], []
    for col in CATEGORICAL:
        oh, levels = _one_hot(_column(fund_attributes, col))
        blocks.append(oh * np.sqrt(w[col]))
        names += [f"{col}={l}" for l in levels]

    risk = _column(fund_attributes, "risk_level").astype(np.float32)
    blocks.append(((risk - 1.0) / 4.0)[:, None] * np.sqrt(w["risk_level"]))
    names.append("risk_level")

    er = np.log1p(_column(fund_attributes, "expense_ratio").astype(np.float32))
    blocks.append(_minmax(er)[:, None] * np.sqrt(w["expense_ratio"]))
    names.append("expense_ratio")

    idx = _column(fund_attributes, "is_index_fund").astype(np.float32)
    blocks.append(idx[:, None] * np.sqrt(w["is_index_fund"]))
    names.append("is_index_fund")

    F = np.hstack(blocks).astype(np.float32)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    return (F, names) if return_names else F
