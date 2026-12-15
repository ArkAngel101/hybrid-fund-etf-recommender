"""Matrix factorisation with an attribute-to-factor mapping for cold funds (owner: Bijay).

Phase 2 advanced technique. Following Gantner et al. (2010), "Learning Attribute-to-Feature
Mappings for Cold-Start Recommendations" (ICDM):

  1. Factorise the warm part of R_train with implicit-feedback ALS (Hu, Koren and Volinsky,
     2008): user factors U, fund factors V.
  2. Learn a mapping from fund attributes F to fund factors on the warm funds only:
     linear (ridge regression, V ~ [F, 1] W) or kNN (feature-similarity-weighted average of the
     factors of the most similar warm funds).
  3. Give every fund a blended factor vector
         v_i = alpha_i * v_i(MF) + (1 - alpha_i) * v_i(mapped),   alpha_i = min(n_i / K, 1)
     where n_i is the fund's number of training interactions. Cold funds (n_i = 0) use the
     mapped vector alone; thin funds borrow from it; well-observed funds keep their MF vector.
  4. Score = U v_i for every fund, so warm and cold funds are ranked on one scale. This is the
     difference from the Phase 1 hybrid, which gave cold funds a neutral CF placeholder.

All functions are NumPy only. Scores are (n_users, n_funds) float32 like every other engine.
"""
import numpy as np


def als_implicit(R, factors=32, reg=0.1, alpha=10.0, iters=15, seed=42):
    """Implicit-feedback ALS. Returns (U, V): (n_users, factors), (n_funds, factors) float64.

    Preference p_ui = 1 if R[u, i] > 0, confidence c_ui = 1 + alpha * R[u, i]. Each half-step
    solves every row in one batched linear solve: A_u = V'V + V'(C_u - I)V + reg I.
    A fund (or user) with no interactions gets a factor vector of zeros.
    """
    R = np.asarray(R, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_u, n_i = R.shape
    U = rng.normal(0, 0.01, (n_u, factors))
    V = rng.normal(0, 0.01, (n_i, factors))
    P = (R > 0).astype(np.float64)
    Cm1 = alpha * R                       # c - 1, zero where unobserved
    for _ in range(iters):
        U = _solve_side(Cm1, P, V, reg)
        V = _solve_side(Cm1.T, P.T, U, reg)
    return U, V


def _solve_side(Cm1, P, Y, reg):
    """Solve for the rows of X given the fixed factors Y (one ALS half-step)."""
    f = Y.shape[1]
    YtY = Y.T @ Y
    outer = np.einsum("jf,jg->jfg", Y, Y).reshape(len(Y), f * f)
    A = (Cm1 @ outer).reshape(-1, f, f) + YtY + reg * np.eye(f)
    b = ((Cm1 + 1.0) * P) @ Y
    X = np.linalg.solve(A, b[..., None])[..., 0]
    X[P.sum(axis=1) == 0] = 0.0
    return X


def fit_mapping(F, V, warm, method="linear", reg=1.0, k=20):
    """Learn attribute -> factor mapping on warm funds; return mapped factors for ALL funds.

    method="linear": ridge regression V_warm ~ [F_warm, 1] W (bias unregularised).
    method="knn": each fund's mapped vector is the cosine-similarity-weighted mean of the MF
                  vectors of its k most similar warm funds (a warm fund excludes itself).
    """
    F = np.asarray(F, dtype=np.float64)
    warm = np.asarray(warm, dtype=bool)
    if method == "linear":
        X = np.hstack([F, np.ones((len(F), 1))])
        Xw = X[warm]
        pen = reg * np.eye(X.shape[1])
        pen[-1, -1] = 0.0
        W = np.linalg.solve(Xw.T @ Xw + pen, Xw.T @ V[warm])
        return X @ W
    if method == "knn":
        Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        S = Fn @ Fn[warm].T
        widx = np.flatnonzero(warm)
        S[widx, np.arange(len(widx))] = -np.inf          # no self-match for warm funds
        kk = min(k, len(widx) - 1)
        top = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        w = np.maximum(np.take_along_axis(S, top, axis=1), 0.0)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.einsum("ik,ikf->if", w, V[warm][top])
    raise ValueError(f"unknown mapping method {method!r}; expected 'linear' or 'knn'")


def blend_weights(R_train, K):
    """alpha_i = min(n_i / K, 1) per fund; K = 0 means 'MF vector for every warm fund'."""
    n = (np.asarray(R_train) > 0).sum(axis=0).astype(np.float64)
    if K <= 0:
        return (n > 0).astype(np.float64)
    return np.minimum(n / K, 1.0)


def valid_features(F):
    """True for funds whose feature row can be mapped: all values finite and not all zero.

    An all-zero row is what the one-hot encoder produces when every attribute is unknown; the
    linear mapping would turn it into the bias vector, i.e. a placeholder, so it counts as invalid.
    """
    F = np.asarray(F, dtype=np.float64)
    finite = np.isfinite(F).all(axis=1)
    nonzero = np.abs(np.where(np.isfinite(F), F, 0.0)).sum(axis=1) > 0
    return finite & nonzero


def mf_map_scores(R_train, F, factors=32, reg=0.1, alpha=10.0, iters=15, map_method="linear",
                  map_reg=1.0, map_k=20, K=0, seed=42, return_parts=False):
    """Full method: ALS + attribute mapping + per-fund alpha. Returns (n_users, n_funds) float32.

    K controls the per-fund blend (see blend_weights). Scorable funds get non-negative scores.

    Missing features (see valid_features): the mapping is fitted only on warm funds with valid
    features. A warm fund with invalid features keeps its pure MF vector (alpha = 1). A cold fund
    with invalid features cannot be scored at all, so it gets -inf and is excluded from the
    candidate pool (top_k never returns a -inf fund); it is never given a placeholder score.
    """
    R = np.asarray(R_train, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    ok = valid_features(F)
    F_safe = np.where(np.isfinite(F), F, 0.0)
    U, V = als_implicit(R, factors=factors, reg=reg, alpha=alpha, iters=iters, seed=seed)
    warm = (R > 0).sum(axis=0) > 0
    V_map = fit_mapping(F_safe, V, warm & ok, method=map_method, reg=map_reg, k=map_k)
    a = np.where(warm & ~ok, 1.0, blend_weights(R, K))[:, None]
    V_final = a * V + (1.0 - a) * V_map
    S = U @ V_final.T
    excluded = ~warm & ~ok
    S = S - S[:, ~excluded].min() if (~excluded).any() else S
    S[:, excluded] = -np.inf
    S = S.astype(np.float32)
    if return_parts:
        return S, {"U": U, "V": V, "V_map": V_map, "alpha": a[:, 0], "excluded": excluded}
    return S
