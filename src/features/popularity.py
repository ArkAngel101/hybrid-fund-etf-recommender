"""Popularity baseline, Configuration A (owner: Khushi)."""
import numpy as np


def popularity_scores(R_train, weighted=False):
    """Score every fund by training popularity, same for every user.

    Popularity = number of users with any interaction with the fund in R_train
    (weighted=True sums the position-weighted signal instead).
    Uses R_train only. Held funds are NOT masked here; masking and the
    suitability filter happen in the top-K step (see docs/data_contract.md).

    Returns scores: (n_users, n_funds) float32, same shape as R_train.
    """
    R = np.asarray(R_train)
    pop = R.sum(axis=0) if weighted else (R > 0).sum(axis=0)
    return np.tile(pop.astype(np.float32), (R.shape[0], 1))
