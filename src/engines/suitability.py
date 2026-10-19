"""Hard suitability filter and top-K generation (owner: Bijay)."""
import numpy as np


def top_k(scores, R_train, user_risk, fund_risk, k=10, apply_suitability=True):
    """Mask already-held funds, apply hard risk-compatibility filter, return top-K fund indices.

    Returns (n_users, k) int array.
    """
    raise NotImplementedError
