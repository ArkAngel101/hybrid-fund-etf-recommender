"""Data sanity plots (owner: Guanglei). Saves figures to results/figures/."""
import matplotlib.pyplot as plt
import numpy as np


def plot_sparsity(R):
    """Interactions-per-user histogram and overall density."""
    raise NotImplementedError


def plot_popularity(R):
    """Fund popularity distribution (long tail)."""
    raise NotImplementedError


def plot_cluster_structure(R, risk_level):
    """Cluster structure by user risk level."""
    raise NotImplementedError
