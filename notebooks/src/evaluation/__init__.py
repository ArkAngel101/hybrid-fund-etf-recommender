"""Evaluation framework (owner: Jiahe).

Adding this file makes `evaluation` an importable package, so the modules can use relative
imports and a notebook can reach them with one line:

    import sys; sys.path.insert(0, "src")
    from evaluation import run_configs, results_table, sample_test_users

Only names other modules and the notebook need are re-exported here.
"""
from .breakdowns import activity_bins, by_activity_level, noise_band, sweep
from .metrics import (
    catalog_coverage,
    cold_fund_recall,
    intra_list_diversity,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    top_k,
)
from .plots import (
    plot_by_activity,
    plot_config_comparison,
    plot_sweeps,
    plot_tradeoff,
)
from .runner import (
    DEFAULT_SAMPLE,
    evaluate_one,
    popularity_reference,
    random_reference,
    results_table,
    run_configs,
    sample_test_users,
    save_breakdown,
    save_table,
)

__all__ = [
    "activity_bins", "by_activity_level", "noise_band", "sweep",
    "catalog_coverage", "cold_fund_recall", "intra_list_diversity", "ndcg_at_k",
    "novelty", "precision_at_k", "recall_at_k", "top_k",
    "plot_by_activity", "plot_config_comparison", "plot_sweeps", "plot_tradeoff",
    "DEFAULT_SAMPLE", "evaluate_one", "popularity_reference", "random_reference",
    "results_table", "run_configs", "sample_test_users", "save_breakdown", "save_table",
]
