"""Ranking and beyond-accuracy metrics (owner: Jiahe).

All take top-K recommendations as (n_users, K) int arrays and held-out relevance as (n_users, n_funds).
"""
import numpy as np


def precision_at_k(topk, R_heldout, k=10):
    raise NotImplementedError


def recall_at_k(topk, R_heldout, k=10):
    raise NotImplementedError


def ndcg_at_k(topk, R_heldout, k=10):
    raise NotImplementedError


def catalog_coverage(topk, n_funds):
    raise NotImplementedError


def novelty(topk, R_train):
    """Mean item self-information, -log2(popularity)."""
    raise NotImplementedError


def cold_fund_recall(topk, R_heldout, cold_flags, k=10):
    """Recall restricted to cold-start funds."""
    raise NotImplementedError
