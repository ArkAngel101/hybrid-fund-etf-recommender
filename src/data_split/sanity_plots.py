"""Data sanity plots for AAI6650 data_v1.

Owner: Guanglei Han

Creates:
- results/figures/data_sparsity.png
- results/figures/fund_popularity.png
- results/figures/risk_cluster_structure.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _ensure_dir(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_sparsity(R, output_dir="results/figures"):
    """Plot interactions per user and return descriptive statistics."""
    R = np.asarray(R)
    counts = np.count_nonzero(R, axis=1)

    out = _ensure_dir(output_dir) / "data_sparsity.png"
    plt.figure(figsize=(7, 4.5))
    bins = np.arange(counts.min(), counts.max() + 2) - 0.5
    plt.hist(counts, bins=bins)
    plt.xlabel("Interactions per user")
    plt.ylabel("Users")
    plt.title("User Interaction Sparsity")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()

    density = np.count_nonzero(R) / R.size
    stats = {
        "users": int(R.shape[0]),
        "funds": int(R.shape[1]),
        "nonzero_interactions": int(np.count_nonzero(R)),
        "density": float(density),
        "sparsity": float(1.0 - density),
        "mean_interactions_per_user": float(counts.mean()),
        "median_interactions_per_user": float(np.median(counts)),
        "min_interactions_per_user": int(counts.min()),
        "max_interactions_per_user": int(counts.max()),
    }
    return stats


def plot_popularity(R, output_dir="results/figures"):
    """Plot fund popularity ranked by number of interacting users."""
    R = np.asarray(R)
    popularity = np.count_nonzero(R, axis=0)
    ranked = np.sort(popularity)[::-1]

    out = _ensure_dir(output_dir) / "fund_popularity.png"
    plt.figure(figsize=(7, 4.5))
    plt.plot(np.arange(1, ranked.size + 1), ranked)
    plt.xlabel("Fund popularity rank")
    plt.ylabel("Users interacting with fund")
    plt.title("Long-Tail Fund Popularity")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()

    total_interactions = popularity.sum()
    top_10_share = (
        ranked[:10].sum() / total_interactions
        if total_interactions else 0.0
    )
    top_22_share = (
        ranked[:22].sum() / total_interactions
        if total_interactions else 0.0
    )

    return {
        "active_funds": int(np.count_nonzero(popularity)),
        "max_users_per_fund": int(popularity.max()),
        "median_users_per_fund": float(np.median(popularity)),
        "top_10_interaction_share": float(top_10_share),
        "top_22_interaction_share": float(top_22_share),
    }


def plot_cluster_structure(
    R,
    risk_level,
    seed=42,
    sample_users=1000,
    output_dir="results/figures",
):
    """Visualize sampled users in the first two SVD coordinates.

    This is a sanity visualization only; risk_level is used for grouping the
    plotted points, not as model input.
    """
    R = np.asarray(R, dtype=np.float32)
    risk_level = np.asarray(risk_level)

    if risk_level.shape != (R.shape[0],):
        raise ValueError(
            f"risk_level must have shape ({R.shape[0]},); "
            f"got {risk_level.shape}."
        )

    rng = np.random.default_rng(seed)
    n = min(sample_users, R.shape[0])
    idx = rng.choice(R.shape[0], size=n, replace=False)

    X = R[idx]
    X = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    coords = U[:, :2] * S[:2]

    out = _ensure_dir(output_dir) / "risk_cluster_structure.png"
    plt.figure(figsize=(7, 5))
    for level in np.unique(risk_level[idx]):
        mask = risk_level[idx] == level
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.65,
            label=f"Risk {level}",
        )
    plt.xlabel("SVD component 1")
    plt.ylabel("SVD component 2")
    plt.title("Latent Interaction Structure by User Risk Level")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()

    variance = S ** 2
    explained = (
        variance[:2].sum() / variance.sum()
        if variance.sum() else 0.0
    )
    return {
        "sample_users": int(n),
        "seed": int(seed),
        "first_two_svd_energy_share": float(explained),
        "risk_levels_in_sample": [
            int(x) for x in np.unique(risk_level[idx])
        ],
    }


def generate_all_sanity_plots(
    R,
    risk_level,
    seed=42,
    output_dir="results/figures",
):
    """Generate all three sanity plots and return their statistics."""
    return {
        "sparsity": plot_sparsity(R, output_dir),
        "popularity": plot_popularity(R, output_dir),
        "cluster_structure": plot_cluster_structure(
            R,
            risk_level,
            seed=seed,
            output_dir=output_dir,
        ),
    }
