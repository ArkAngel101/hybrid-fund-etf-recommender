"""Per-activity breakdown and sensitivity sweeps (owner: Jiahe)."""
import numpy as np

from .metrics import precision_at_k, top_k
from .runner import evaluate_one


def activity_bins(R_train, n_bins=4):
    """Quantile edges over training interaction counts.

    Quantiles rather than fixed widths because fund holdings are long-tailed: equal-width
    bins would put almost everyone in the first one and prove nothing.
    """
    activity = (R_train > 0).sum(axis=1)
    edges = np.quantile(activity, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1          # make the top bin closed
    return edges


def by_activity_level(score_matrices, R_train, R_test, bins, k=10, user_idx=None):
    """Metrics split by user activity level (for the sparsity analysis).

    `bins` is a sequence of edges, e.g. from activity_bins(). Pass the same `user_idx` the
    headline table used, or the strata are drawn from a different population.

    How to read it. CF falling off in the low-activity stratum is sparsity, and the hybrid
    should recover some of it. CF flat and low across every stratum is not sparsity — it
    is the signal or the implementation, and more data will not fix it.
    """
    if user_idx is None:
        user_idx = np.arange(R_train.shape[0])
    tr, te = R_train[user_idx], R_test[user_idx]
    rel = te > 0
    activity = (tr > 0).sum(axis=1)

    topks = {name: top_k(s[user_idx], tr, k=k) for name, s in score_matrices.items()}
    out = []
    for i in range(len(bins) - 1):
        in_bin = (activity >= bins[i]) & (activity < bins[i + 1]) & (rel.sum(axis=1) > 0)
        if not in_bin.any():
            continue
        row = {"bin": f"{bins[i]:.0f}-{bins[i + 1]:.0f}", "n_users": int(in_bin.sum())}
        for name in sorted(topks):
            row[name] = precision_at_k(topks[name][in_bin], rel[in_bin], k=k)
        out.append(row)
    return out


def sweep(param_name, values, build_scores_fn, R_train, R_val, cold_flags,
          F=None, k=10, user_idx=None, batch_size=500, allowed=None):
    """Sensitivity sweep over k or switching threshold (on validation).

    build_scores_fn(value) -> score matrix of R_train's shape.

    Validation only. Sweeping on test and then reporting the best value is picking a
    parameter with the answer in hand, and the reported number stops being an estimate of
    anything.

    `allowed` is the suitability filter, full size as in run_configs; sliced here. Pass it
    whenever the configuration being swept is one that runs filtered, or the sweep tunes a
    parameter under conditions the final table will not reproduce.

    What the sweep is for is not finding the best value — it is showing whether the
    conclusion survives the neighbourhood. A metric that swings wildly across the grid is
    a result about one lucky parameter, and the report should say so.
    """
    if user_idx is None:
        user_idx = np.arange(R_train.shape[0])
    tr, va = R_train[user_idx], R_val[user_idx]
    al = allowed[user_idx] if (allowed is not None and np.ndim(allowed) == 2) else allowed
    out = []
    for v in values:
        s = build_scores_fn(v)
        row = evaluate_one(f"{param_name}={v}", s[user_idx], tr, va,
                           cold_flags=cold_flags, F=F, k=k, batch_size=batch_size,
                           allowed=al)
        row[param_name] = v
        out.append(row)
    return {"param": param_name, "rows": out, "n_users": int(len(user_idx)), "k": k}


def noise_band(value, n_users):
    """Two standard errors for a rate measured over n_users, as a rough comparison band.

    Treats the per-user metric as a proportion, which understates the spread for Recall
    and NDCG but is the right order of magnitude. Use it to avoid reporting a difference
    of 0.003 between two configs as if it meant something.
    """
    if n_users <= 0:
        return float("nan")
    return float(2.0 * np.sqrt(max(value * (1.0 - value), 0.0) / n_users))
