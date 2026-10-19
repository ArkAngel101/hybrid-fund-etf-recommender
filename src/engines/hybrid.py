"""Switching-then-cascade hybrid (owner: Bijay)."""
import numpy as np


def hybrid_scores(R_train, cf_scores, cbf_scores, cold_flags, min_interactions=5, n_candidates=100):
    """Switch to CBF for users/funds with < min_interactions; otherwise re-rank CF candidates by CBF score.

    Returns (n_users, n_funds) float32.
    """
    raise NotImplementedError
