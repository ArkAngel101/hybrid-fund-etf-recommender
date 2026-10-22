"""Result plots (owner: Jiahe). Saves to results/figures/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIGDIR = Path(__file__).resolve().parents[2] / "results" / "figures"


def _save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")
    return path


def plot_config_comparison(metric_tables, save_as="configs.png"):
    """Accuracy against reach, one panel each, configs on the x axis.

    Deliberately not one bar chart of Precision. The point of the table is that the
    configs trade against each other, and a single-metric chart hides exactly that: it
    makes config C look like a regression when it is buying coverage with precision.
    """
    rows = metric_tables["rows"]
    k = metric_tables["k"]
    names = [r["config"] for r in rows]
    x = np.arange(len(names))

    panels = [
        (f"Precision@{k}", "relevance"),
        ("Coverage", "share of catalogue reached"),
        ("Novelty", "mean self-information (bits)"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    for ax, (col, label) in zip(np.atleast_1d(axes), panels):
        vals = [r.get(col, np.nan) for r in rows]
        ax.bar(x, vals)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_title(col)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Configurations on identical splits "
                 f"(n_users = {metric_tables['n_users']}, k = {k})")
    fig.tight_layout()
    return _save(fig, save_as)


def plot_tradeoff(metric_tables, save_as="tradeoff.png"):
    """Precision against coverage, one point per config, labelled.

    The figure the report argues from. Up and to the right is better on both; everything
    else on the plane is a choice someone has to justify.
    """
    rows = metric_tables["rows"]
    k = metric_tables["k"]
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for r in rows:
        ax.scatter(r["Coverage"], r[f"Precision@{k}"], s=70)
        ax.annotate(r["config"], (r["Coverage"], r[f"Precision@{k}"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Catalog coverage")
    ax.set_ylabel(f"Precision@{k}")
    ax.set_title("Accuracy against reach")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_sweeps(sweep_results, metric=None, save_as=None):
    """One line per swept parameter value. Accepts one sweep dict or a list of them."""
    sweeps = [sweep_results] if isinstance(sweep_results, dict) else list(sweep_results)
    fig, axes = plt.subplots(1, len(sweeps), figsize=(4.6 * len(sweeps), 3.6), squeeze=False)
    for ax, sw in zip(axes[0], sweeps):
        col = metric or f"Precision@{sw['k']}"
        xs = [r[sw["param"]] for r in sw["rows"]]
        ys = [r[col] for r in sw["rows"]]
        ax.plot(xs, ys, marker="o")
        ax.set_xlabel(sw["param"])
        ax.set_ylabel(col)
        ax.set_title(f"sensitivity to {sw['param']}")
        ax.grid(alpha=0.3)
    fig.suptitle("Validation set only — the test set is used once, for the final table")
    fig.tight_layout()
    return _save(fig, save_as or "sweeps.png")


def plot_by_activity(breakdown, save_as="by_activity.png"):
    """Precision per activity stratum, grouped bars, one group per bin.

    Flat across bins means the limit is not sparsity.
    """
    names = [c for c in breakdown[0] if c not in ("bin", "n_users")]
    x = np.arange(len(breakdown))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(1.9 * len(breakdown) + 3, 3.8))
    for i, n in enumerate(names):
        ax.bar(x + i * width, [b[n] for b in breakdown], width, label=n)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels([f"{b['bin']}\nn={b['n_users']}" for b in breakdown])
    ax.set_xlabel("training interactions per user")
    ax.set_ylabel("Precision@10")
    ax.set_title("Accuracy by user activity level")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_as)
