"""Hyperparameter tuning on the VALIDATION set only (owner: Bijay). Never touch R_test here."""
import numpy as np


def tune(R_train, R_val, grid):
    """Tune k, shrinkage and switching threshold on R_val. Returns best parameter dict."""
    raise NotImplementedError
