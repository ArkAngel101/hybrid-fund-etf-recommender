"""Hard suitability filter and top-K generation (owner: Bijay)."""
import numpy as np


def suitability_mask(user_risk, fund_risk, tolerance=0):
    """(n_users, n_funds) bool: True where fund_risk <= user_risk + tolerance.

    The risk scale is an integer ordering (higher = riskier). tolerance=0 is the strict rule.
    """
    user_risk = np.asarray(user_risk)
    fund_risk = np.asarray(fund_risk)
    return fund_risk[None, :] <= (user_risk[:, None] + tolerance)


def top_k(scores, R_train, user_risk, fund_risk, k=10, tolerance=0, apply_suitability=True,
          exclude=None, batch_size=1000):
    """Mask already-held funds, apply the hard risk filter, return top-K fund indices per user.

    exclude: optional extra (n_users, n_funds) matrix of funds to hide as well (e.g. R_val when
             producing test-time lists).
    Returns (n_users, k) int array, best first. Slots with no eligible fund are -1.
    """
    n_users, n_funds = scores.shape
    k_eff = min(k, n_funds)
    out = np.full((n_users, k), -1, dtype=np.int64)
    for start in range(0, n_users, batch_size):
        stop = min(start + batch_size, n_users)
        s = np.array(scores[start:stop], dtype=np.float32)
        blocked = np.asarray(R_train[start:stop]) > 0
        if exclude is not None:
            blocked |= np.asarray(exclude[start:stop]) > 0
        if apply_suitability:
            blocked |= ~suitability_mask(user_risk[start:stop], fund_risk, tolerance)
        s[blocked] = -np.inf
        idx = np.argpartition(-s, k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(stop - start)[:, None]
        order = np.argsort(-s[rows, idx], axis=1, kind="stable")
        idx = idx[rows, order]
        valid = np.isfinite(s[rows, idx])
        out[start:stop, :k_eff] = np.where(valid, idx, -1)
    return out
