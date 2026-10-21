"""Experiment runner for Configurations A-E (owner: Jiahe)."""
import numpy as np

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

#: Printed beside every table. Changing it invalidates comparisons against earlier runs.
DEFAULT_SAMPLE = 2000


def sample_test_users(n_users, n_sample=DEFAULT_SAMPLE, seed=None):
    """Fixed random sample of test users. Report n_sample and seed.

    Returns sorted indices, so the same seed gives the same users in the same order on any
    machine. If n_sample >= n_users every user is returned and the sample is the population.

    Seed is required in practice: a sweep that redraws its users between parameter values
    is measuring the draw as much as the parameter.
    """
    if n_sample >= n_users:
        return np.arange(n_users)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_users, size=n_sample, replace=False))


def evaluate_one(name, scores, R_train, R_heldout, cold_flags=None, F=None,
                 k=10, allowed=None, batch_size=500):
    """Every metric for one score matrix. Returns a dict, one row of the results table.

    Batched over users so peak memory stays near batch_size x n_funds instead of
    n_users x n_funds. At 10,000 x 600 the whole thing fits anyway, but the sweeps call
    this dozens of times and Colab kernels die quietly rather than loudly.
    """
    idx = np.arange(scores.shape[0])
    chunks = [top_k(scores[i:i + batch_size], R_train[i:i + batch_size], k=k,
                    allowed=allowed if allowed is None or allowed.ndim == 1
                    else allowed[i:i + batch_size])
              for i in range(0, len(idx), batch_size)]
    topk = np.vstack(chunks)

    rec, n_rec = recall_at_k(topk, R_heldout, k=k)
    row = {
        "config": name,
        f"Precision@{k}": precision_at_k(topk, R_heldout, k=k),
        f"Recall@{k}": rec,
        f"NDCG@{k}": ndcg_at_k(topk, R_heldout, k=k),
        "Coverage": catalog_coverage(topk, scores.shape[1]),
        "Novelty": novelty(topk, R_train),
        "_users_scored": int(n_rec),
    }
    if cold_flags is not None:
        cold, n_cold = cold_fund_recall(topk, R_heldout, cold_flags, k=k)
        row[f"ColdRecall@{k}"] = cold
        row["_users_with_cold"] = int(n_cold)
    if F is not None:
        row[f"ILD@{k}"] = intra_list_diversity(topk, F)
    return row


def run_configs(score_matrices, R_train, R_test, cold_flags, user_idx,
                F=None, k=10, batch_size=500, allowed=None):
    """Evaluate configs on identical splits and the same users, in batches.

    score_matrices: dict like {"A": ..., "B": ..., "C": ..., "D": ..., "E": ...}
    Returns a dict of metric tables.

    Every config is sliced to the same `user_idx` before anything is computed. That is the
    whole point of passing the sample in rather than drawing it here — two configs
    evaluated on two different user samples are not comparable, and nothing in the numbers
    would reveal it.

    `allowed` is the suitability filter, applied identically to every config so the filter
    is not silently part of what the comparison attributes to config E. If E is supposed to
    be the only one filtered, call this twice and say so in the table.
    """
    tr = R_train[user_idx]
    te = R_test[user_idx]
    rows = []
    for name in sorted(score_matrices):
        s = score_matrices[name]
        if s.shape != R_train.shape:
            raise ValueError(
                f"config {name}: scores are {s.shape}, expected {R_train.shape}. "
                "Rows are users and columns are funds, in data-contract order."
            )
        rows.append(evaluate_one(
            name, s[user_idx], tr, te, cold_flags=cold_flags, F=F, k=k,
            allowed=allowed, batch_size=batch_size,
        ))
    return {"rows": rows, "n_users": int(len(user_idx)), "k": k}


def random_reference(shape, seed=0):
    """Random scores. Not a configuration — a floor.

    Any config that does not beat this is broken rather than merely weak, and that is
    worth being able to say with a number.
    """
    return np.random.default_rng(seed).random(shape)


def popularity_reference(R_train):
    """Recommend what most users interacted with. The other reference point.

    Config A is this. Kept here too so a sweep can call it without importing from
    another member's module.
    """
    return np.tile((R_train > 0).sum(axis=0).astype(float), (R_train.shape[0], 1))


def results_table(result, drop_private=True):
    """Format run_configs output as plain text. No pandas — numpy and matplotlib only."""
    rows = result["rows"]
    if not rows:
        return ""
    cols = [c for c in rows[0] if c != "config" and not (drop_private and c.startswith("_"))]
    w = max(len(r["config"]) for r in rows) + 2
    out = ["config".ljust(w) + "".join(c.rjust(14) for c in cols)]
    for r in rows:
        out.append(r["config"].ljust(w)
                   + "".join(f"{r.get(c, float('nan')):.4f}".rjust(14) for c in cols))
    out.append(f"\nn_users = {result['n_users']}, k = {result['k']}")
    text = "\n".join(out)
    print(text)
    return text
