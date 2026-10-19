"""Content-based engine (owner: Bijay)."""
import numpy as np


def user_profiles(R_train, F, decay=0.9):
    """Decayed, position-weighted user profile in feature space. Returns (n_users, d) float32."""
    raise NotImplementedError


def cbf_scores(profiles, F):
    """Cosine scoring of every fund (including cold-start funds). Returns (n_users, n_funds) float32."""
    raise NotImplementedError
