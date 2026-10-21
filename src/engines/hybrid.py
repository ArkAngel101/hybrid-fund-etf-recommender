"""Switching-then-cascade hybrid (owner: Bijay)."""
import numpy as np


def _minmax_rows(x, mask):
    """Per-row min-max scaling of x over `mask` entries to [0, 1]; constant/empty rows -> 0."""
    lo = np.where(mask, x, np.inf).min(axis=1, keepdims=True)
    hi = np.where(mask, x, -np.inf).max(axis=1, keepdims=True)
    span = hi - lo
    ok = np.isfinite(span) & (span > 0)
    return np.where(mask & ok, (x - np.where(ok, lo, 0)) / np.where(ok, span, 1), 0.0)


def hybrid_scores(R_train, cf_scores, cbf_scores, min_interactions=5, n_candidates=100,
                  cold_flags=None, cbf_weight=1.0):
    """Switch to CBF for cold users/funds; otherwise re-rank CF candidates by CBF score.

    Switching:
      - cold user: fewer than `min_interactions` training interactions -> scored by CBF on every fund.
      - cold fund: fewer than `min_interactions` training interactions (or flagged in cold_flags)
        -> CF cannot score it, so it is scored by CBF.
    Cascade (warm users): candidates = top `n_candidates` not-yet-held warm funds by CF score;
        the pool is these candidates plus all cold funds.
    Re-ranking: within the pool, score = (1 - w) * CF + w * CBF, each min-max scaled per user
        (w = cbf_weight). w = 1 is the pure "re-rank CF candidates by CBF score" of the design;
        w < 1 keeps some CF signal, useful when fund features are weak. Cold funds have no CF
        evidence, so they get the user's mean candidate CF value (neutral prior).

    Returns (n_users, n_funds) float32. Pool entries are score + 2 (so they are > 0 and above
    everything else); funds outside the pool score 0. Held funds are removed later in top_k.
    """
    R = np.asarray(R_train)
    n_users, n_funds = R.shape
    obs = R > 0
    cold_fund = (obs.sum(axis=0) < min_interactions)
    if cold_flags is not None:
        cold_fund = cold_fund | np.asarray(cold_flags, dtype=bool)
    cold_user = obs.sum(axis=1) < min_interactions

    cf = np.where(obs | cold_fund[None, :], -np.inf, cf_scores)   # candidates: warm, not held
    n_cand = min(n_candidates, int((~cold_fund).sum()))
    cand = np.zeros((n_users, n_funds), dtype=bool)
    if n_cand > 0:
        idx = np.argpartition(-cf, n_cand - 1, axis=1)[:, :n_cand]
        rows = np.arange(n_users)[:, None]
        cand[rows, idx] = np.isfinite(cf[rows, idx])
    pool = cand | cold_fund[None, :]
    pool[cold_user] = True

    cbf_n = _minmax_rows(cbf_scores, pool)
    cf_n = _minmax_rows(np.where(cand, cf_scores, 0.0), cand)
    n_c = np.maximum(cand.sum(axis=1, keepdims=True), 1)
    cf_n = np.where(cand, cf_n, np.where(pool, cf_n.sum(axis=1, keepdims=True) / n_c, 0.0))

    w = np.where(cold_user, 1.0, cbf_weight)[:, None]
    final = (1.0 - w) * cf_n + w * cbf_n
    return np.where(pool, final + 2.0, 0.0).astype(np.float32)
