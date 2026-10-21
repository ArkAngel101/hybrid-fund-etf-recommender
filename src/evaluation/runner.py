"""Experiment runner for Configurations A-E (owner: Jiahe)."""
import io
from pathlib import Path

import numpy as np

#: Tables land here; figures land in the sibling directory via plots.py.
TABLEDIR = Path(__file__).resolve().parents[2] / "results" / "tables"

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
    n = scores.shape[0]
    if allowed is not None and np.ndim(allowed) == 2 and allowed.shape[0] != n:
        # Caller handed a full-size mask with a sampled score matrix. Batching would line
        # the two up by position, the shapes would agree, and every user would be scored
        # against a different user's eligible funds — with no error. Refuse instead.
        raise ValueError(
            f"allowed has {allowed.shape[0]} rows but there are {n} users here. "
            "A per-user mask must be sliced the same way the scores were: pass "
            "allowed[user_idx], not the full mask."
        )
    chunks = [top_k(scores[i:i + batch_size], R_train[i:i + batch_size], k=k,
                    allowed=allowed if allowed is None or np.ndim(allowed) == 1
                    else allowed[i:i + batch_size])
              for i in range(0, n, batch_size)]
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

    Pass `allowed` at **full** size, (n_users, n_funds) or (n_funds,). It is sliced by
    `user_idx` here, exactly like the scores and the splits. Slicing it yourself as well
    would sample the sample.
    """
    tr = R_train[user_idx]
    te = R_test[user_idx]
    al = allowed[user_idx] if (allowed is not None and np.ndim(allowed) == 2) else allowed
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
            allowed=al, batch_size=batch_size,
        ))
    return {"rows": rows, "n_users": int(len(user_idx)), "k": k}


def random_reference(shape, seed=0):
    """Random scores. Not a configuration — a floor.

    Any config that does not beat this is broken rather than merely weak, and that is
    worth being able to say with a number.
    """
    return np.random.default_rng(seed).random(shape)


def popularity_reference(R_train):
    """Recommend what most users interacted with. A sanity reference, not Config A.

    **Config A is `src/features/popularity.popularity_scores`, which is Khushi's.** Build the
    results table from that one. This exists so a sweep or a smoke test can get a popularity
    floor without reaching into another member's module, and because a config that scores
    below this one is broken rather than merely weak.

    Counting users is deliberate and matches how relevance is defined here: every metric
    treats a held-out interaction as relevant when `R_test > 0`, whatever its weight, so a
    baseline ranked by summed signal strength would optimise for something the metrics do
    not reward. Measured on the TEMP split the two agree anyway — Precision@10 of 0.0327
    against 0.0329, a gap about two percent of the 2SE band, with identical top-20 funds —
    because the weighted-to-count ratio per fund stays between 1.81 and 2.43 and a monotone
    rescale cannot reorder anything. If relevance ever becomes threshold-based, the summed
    version is the matching choice and `popularity_scores(..., weighted=True)` already has it.
    """
    return np.tile((R_train > 0).sum(axis=0).astype(float), (R_train.shape[0], 1))


def results_table(result, drop_private=True, save_as=None):
    """Format run_configs output as plain text. No pandas — numpy and matplotlib only.

    `save_as` also writes a CSV to `results/tables/`, which is what the report and slides
    should quote from. Printing alone is not enough: a number read off a console that has
    since scrolled away cannot be traced back to the run that produced it.

    The CSV keeps the private columns (`_users_scored`, `_users_with_cold`) even though the
    printed table hides them. Those counts are what tell a reader whether a recall figure
    was averaged over two thousand users or over ninety.
    """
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
    if save_as:
        save_table(result, save_as)
    return text


def save_table(result, name):
    """Write a run_configs result to `results/tables/<name>` as CSV. Returns the path."""
    TABLEDIR.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]
    cols = [c for c in rows[0] if c != "config"]
    path = TABLEDIR / name
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# n_users={result['n_users']} k={result['k']}\n")
        fh.write("config," + ",".join(cols) + "\n")
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, float("nan"))
                vals.append(str(int(v)) if c.startswith("_") else f"{v:.6f}")
            fh.write(f"\"{r['config']}\"," + ",".join(vals) + "\n")
    print(f"saved {path}")
    return path


def save_breakdown(rows, name):
    """Write a by_activity_level breakdown to `results/tables/<name>` as CSV."""
    TABLEDIR.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    path = TABLEDIR / name
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(
                str(r[c]) if c in ("bin", "n_users") else f"{r[c]:.6f}" for c in cols) + "\n")
    print(f"saved {path}")
    return path
