"""Smoke tests for the sanity-plot module."""

import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_split.sanity_plots import (
    plot_sparsity,
    plot_popularity,
    plot_cluster_structure,
)


def toy_data(seed=42):
    rng = np.random.default_rng(seed)
    R = np.zeros((120, 40), dtype=np.float32)
    for u in range(R.shape[0]):
        items = rng.choice(R.shape[1], size=10, replace=False)
        R[u, items] = 1.0
    risk = rng.integers(1, 6, size=R.shape[0])
    return R, risk


def main():
    R, risk = toy_data()
    with tempfile.TemporaryDirectory() as tmp:
        a = plot_sparsity(R, tmp)
        b = plot_popularity(R, tmp)
        c = plot_cluster_structure(
            R, risk, seed=42, sample_users=80, output_dir=tmp
        )
        assert a["users"] == 120
        assert b["active_funds"] > 0
        assert c["sample_users"] == 80
    print("All sanity-plot tests passed.")


if __name__ == "__main__":
    main()
