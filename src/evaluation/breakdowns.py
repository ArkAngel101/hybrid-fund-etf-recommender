"""Per-activity breakdown and sensitivity sweeps (owner: Jiahe)."""
import numpy as np


def by_activity_level(score_matrices, R_train, R_test, bins):
    """Metrics split by user activity level (for the sparsity analysis)."""
    raise NotImplementedError


def sweep(param_name, values, build_scores_fn, R_train, R_val, cold_flags):
    """Sensitivity sweep over k or switching threshold (on validation)."""
    raise NotImplementedError
