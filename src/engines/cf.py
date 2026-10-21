"""Collaborative filtering engines (owner: Bijay).

Shapes follow docs/data_contract.md: rows = users, columns = funds, float32.
"""
import numpy as np


CENTERINGS = ("all", "observed")


def _center_by_user(R, center="all"):
    """Remove each user's mean level so heavy and light users are comparable.

    center="all" (default): subtract the user's mean over ALL funds, so funds the user did not touch
        count as zero. Touched funds stay positive, which keeps "held together" in the similarity.
        Suited to implicit data, where a missing interaction means "no signal", not "unknown rating".
    center="observed": subtract the mean over only the funds the user touched (the textbook
        adjusted cosine for explicit ratings); unobserved entries stay 0. With ~6 touched funds
        scored 1.0 / 0.7 / 0.4 this leaves only the strength differences, and a user whose touched
        scores are all identical becomes an all-zero row. On data_v1 it scores well below plain
        cosine, so it is kept only as the comparison.
    """
    if center not in CENTERINGS:
        raise ValueError(f"center must be one of {CENTERINGS}, got {center!r}")
    if center == "all":
        return (R - R.mean(axis=1, keepdims=True)).astype(np.float32)
    obs = R > 0
    n_obs = obs.sum(axis=1)
    mean_u = np.divide(R.sum(axis=1), n_obs, out=np.zeros(R.shape[0], dtype=np.float32),
                       where=n_obs > 0)
    return np.where(obs, R - mean_u[:, None], 0.0).astype(np.float32)


def iuf_weights(R_train):
    """Inverse user frequency per fund: log(N / n_j). Funds nobody holds get weight 0.

    Applied to the *evidence* funds when scoring (see item_cf_scores). A per-column weight
    cancels out inside an item-item cosine, so it only has an effect at the aggregation step.
    """
    n_users = R_train.shape[0]
    n_j = (R_train > 0).sum(axis=0)
    w = np.zeros(R_train.shape[1], dtype=np.float32)
    held = n_j > 0
    w[held] = np.log(n_users / n_j[held])
    return w


def item_similarity(R_train, adjusted=True, shrinkage=0.0, center="all"):
    """Item-item similarity, (n_funds, n_funds) float32, zero diagonal.

    adjusted=False -> plain cosine on R_train (Config B).
    adjusted=True  -> adjusted cosine (user-mean centered, see `center`); combine with iuf_weights()
                      in item_cf_scores for the IUF-weighted version (Config C).
    center         -> "all" (default) or "observed"; see _center_by_user. Ignored if adjusted=False.
    shrinkage      -> sim *= n_ij / (n_ij + shrinkage), n_ij = users holding both funds.
    """
    R = np.asarray(R_train, dtype=np.float32)
    X = _center_by_user(R, center) if adjusted else R
    num = X.T @ X
    norms = np.sqrt(np.diag(num))
    denom = np.outer(norms, norms)
    sim = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
    if shrinkage > 0:
        obs = (R > 0).astype(np.float32)
        n_ij = obs.T @ obs
        sim = sim * (n_ij / (n_ij + shrinkage))
    np.fill_diagonal(sim, 0.0)
    return sim.astype(np.float32)


def top_k_neighbors(sim, k):
    """Keep, for each fund (column), only its k most similar funds with positive similarity.

    Returns S of the same shape as sim, S[j, i] = sim[j, i] if j is among i's top-k else 0.
    """
    n = sim.shape[0]
    k = min(k, n - 1)
    pos = np.where(sim > 0, sim, 0.0)
    idx = np.argpartition(-pos, k - 1, axis=0)[:k]
    S = np.zeros_like(pos)
    cols = np.broadcast_to(np.arange(pos.shape[1]), idx.shape)
    S[idx, cols] = pos[idx, cols]
    return S


def item_cf_scores(R_train, sim, k=50, fund_weights=None):
    """Score every fund for every user from the user's holdings and item-item similarity.

    score(u, i) = sum_{j in top-k neighbors of i} w_j * R[u, j] * sim(j, i)

    fund_weights: optional (n_funds,) evidence weights, e.g. iuf_weights(R_train).
    Returns (n_users, n_funds) float32. Funds with no neighbors (cold-start) score 0.
    """
    R = np.asarray(R_train, dtype=np.float32)
    S = top_k_neighbors(sim, k)
    evidence = R if fund_weights is None else R * np.asarray(fund_weights, dtype=np.float32)[None, :]
    return (evidence @ S).astype(np.float32)


def user_cf_scores(R_train, risk_level, k=50, chunk_size=500, center="all"):
    """Comparison variant: user-based CF restricted to same-risk-profile neighbors.

    Adjusted (user-centered) cosine between users, neighbors limited to users with the same
    risk_level, top-k kept. Computed in chunks so the full user-user matrix is never built.
    Returns (n_users, n_funds) float32.
    """
    R = np.asarray(R_train, dtype=np.float32)
    risk_level = np.asarray(risk_level)
    n_users = R.shape[0]
    X = _center_by_user(R, center)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)

    scores = np.zeros_like(R)
    kk = min(k, n_users - 1)
    for start in range(0, n_users, chunk_size):
        stop = min(start + chunk_size, n_users)
        sim = Xn[start:stop] @ Xn.T                                  # (chunk, n_users)
        same_risk = risk_level[start:stop, None] == risk_level[None, :]
        sim = np.where(same_risk, sim, 0.0)
        sim[np.arange(stop - start), np.arange(start, stop)] = 0.0   # no self-neighbor
        sim = np.where(sim > 0, sim, 0.0)
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        W = np.zeros_like(sim)
        rows = np.arange(stop - start)[:, None]
        W[rows, idx] = sim[rows, idx]
        scores[start:stop] = W @ R
    return scores.astype(np.float32)
