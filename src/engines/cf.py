"""Collaborative filtering engines (owner: Bijay)."""
import numpy as np


def item_similarity(R_train, adjusted=True, iuf=True, shrinkage=0.0):
    """Item-item similarity, (n_funds, n_funds) float32.

    adjusted=False, iuf=False -> plain cosine (Config B).
    adjusted=True,  iuf=True  -> IUF-weighted adjusted cosine (Config C).
    """
    raise NotImplementedError


def item_cf_scores(R_train, sim, k=50):
    """Score all funds for all users from the k most similar items. Returns (n_users, n_funds) float32."""
    raise NotImplementedError


def user_cf_scores(R_train, risk_level, k=50, chunk_size=500):
    """Comparison variant: user-based CF restricted to risk-profile neighbors, computed in chunks."""
    raise NotImplementedError
