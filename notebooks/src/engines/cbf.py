"""Content-based engine (owner: Bijay)."""
import numpy as np


def user_profiles(R_train, F, decay=0.9, recency=None):
    """Decayed, position-weighted user profile in feature space. Returns (n_users, d) float32.

    Each held fund contributes its feature row F[j] with weight R[u, j] * decay ** rank, where
    rank 0 is the user's most important interaction. Importance is the interaction strength
    (position weight: holdings > purchases > watchlist adds). If `recency` (n_users, n_funds;
    larger = more recent) is given, rank by recency instead. The profile is the weighted mean.
    Users with no interactions get an all-zero profile.
    """
    R = np.asarray(R_train, dtype=np.float32)
    F = np.asarray(F, dtype=np.float32)
    obs = R > 0
    key = R if recency is None else np.asarray(recency, dtype=np.float64)
    key = np.where(obs, key, -np.inf)
    order = np.argsort(-key, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(R.shape[1])[None, :].repeat(R.shape[0], axis=0), axis=1)
    W = np.where(obs, R * np.power(np.float32(decay), ranks), 0.0).astype(np.float32)
    total = W.sum(axis=1, keepdims=True)
    P = W @ F
    return np.divide(P, total, out=np.zeros_like(P), where=total > 0).astype(np.float32)


def cbf_scores(profiles, F):
    """Cosine similarity of each user profile with every fund's feature vector.

    Works for cold-start funds because it only needs F. Returns (n_users, n_funds) float32.
    """
    P = np.asarray(profiles, dtype=np.float32)
    F = np.asarray(F, dtype=np.float32)
    pn = np.linalg.norm(P, axis=1, keepdims=True)
    fn = np.linalg.norm(F, axis=1, keepdims=True)
    Pn = np.divide(P, pn, out=np.zeros_like(P), where=pn > 0)
    Fn = np.divide(F, fn, out=np.zeros_like(F), where=fn > 0)
    return (Pn @ Fn.T).astype(np.float32)
