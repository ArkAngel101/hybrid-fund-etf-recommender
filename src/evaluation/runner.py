"""Experiment runner for Configurations A-E (owner: Jiahe)."""
import numpy as np


def sample_test_users(n_users, n_sample=2000, seed=None):
    """Fixed random sample of test users. Report n_sample and seed."""
    raise NotImplementedError


def run_configs(score_matrices, R_train, R_test, cold_flags, user_idx, batch_size=500):
    """Evaluate configs on identical splits and the same users, in batches.

    score_matrices: dict like {"A": ..., "B": ..., "C": ..., "D": ..., "E": ...}
    Returns a dict of metric tables.
    """
    raise NotImplementedError
