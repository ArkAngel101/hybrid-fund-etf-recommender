"""Cold-start fund holdout and per-user train/val/test split (owner: Guanglei)."""
import numpy as np


def make_cold_flags(R, n_cold=60, seed=None):
    """Choose ~n_cold funds with no training interactions.

    R: (n_users, n_funds) float32.
    Returns cold_flags: (n_funds,) bool, True for cold-start funds.
    """
    raise NotImplementedError


def split_per_user(R, cold_flags, val_frac=0.2, test_frac=0.2, seed=None):
    """Per-user holdout of interactions.

    Cold-start funds' interactions are removed from R_train (they go to val/test only).
    Returns R_train, R_val, R_test: each (n_users, n_funds) float32.
    """
    raise NotImplementedError
