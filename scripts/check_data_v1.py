"""Sanity-check data_v1 against the properties promised in docs/data_contract.md.

    python scripts/check_data_v1.py

Uses the truth file (allowed here: this script CHECKS the data, it is not a model).
Also confirms the generator is reproducible from its seed.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_gen.generate_data_v1 import (AFFINITY_BETA, SEED, TASTE_GAMMA, generate)  # noqa: E402
from src.data_gen.load_data import load_data_v1, load_truth_v1                          # noqa: E402


def hit_at_10(scores, R, held):
    s = np.where(R > 0, -np.inf, scores)
    top = np.argpartition(-s, 9, axis=1)[:, :10]
    return float((top == held[:, None]).any(axis=1).mean())


def main():
    d, t = load_data_v1(), load_truth_v1()
    R, risk, cl = d["R"], d["risk_level"], t["user_cluster"]
    n_u, n_f = R.shape
    obs = R > 0
    per_user, per_fund = obs.sum(1), obs.sum(0)
    ok = lambda c: "OK " if c else "FAIL"
    print(f"shape {R.shape} dtype {R.dtype} | seed {d['seed']}")
    print(ok(R.shape == (10000, 600) and R.dtype == np.float32), "contract shape/dtype")
    print(ok(per_user.min() >= 8 and per_user.max() <= 15), f"interactions/user {per_user.min()}-{per_user.max()} mean {per_user.mean():.2f}")
    print(ok(0.015 <= obs.mean() <= 0.025), f"density {obs.mean():.2%}")
    print("   weights:", {float(v): int(c) for v, c in zip(*np.unique(R[obs], return_counts=True))})
    print(ok(len(np.unique(cl)) == 5), "clusters sizes", np.bincount(cl).tolist(), "| risk_level counts", np.bincount(risk)[1:].tolist())
    share = np.bincount(cl) / n_u
    expected = 1 - 0.15 * (1 - 0.5 * (share[0] + share[-1]))      # a flip at the scale's edge is clipped back
    print(ok(abs((risk == cl + 1).mean() - expected) < 0.01), f"risk_level matches true cluster for {(risk == cl + 1).mean():.1%} of users (expected {expected:.1%}: 15% flip, clipped at the ends)")

    srt = np.sort(per_fund)[::-1]
    gini = (2 * np.arange(1, n_f + 1) - n_f - 1) @ np.sort(per_fund) / (n_f * per_fund.sum())
    print(ok(srt[:20].sum() / per_fund.sum() > 0.2), f"long tail: top-10 funds {srt[:10].sum() / per_fund.sum():.1%}, top-20 {srt[:20].sum() / per_fund.sum():.1%} of interactions, gini {gini:.2f}")
    print(f"   fund interaction counts: min {per_fund.min()}, median {int(np.median(per_fund))}, max {per_fund.max()}")
    draws = np.array([per_fund[np.random.default_rng(s).choice(n_f, 60, replace=False)].sum() for s in range(300)])
    print(ok(draws.min() > 3000), f"cold-start power: a uniform random 60-fund holdout carries {int(np.percentile(draws, 5))}-{int(np.percentile(draws, 95))} interactions (5th-95th pct; mean {int(draws.mean())}) to split between val and test")
    idx = d["fund_attributes"]["is_index_fund"].astype(bool)
    print(f"   index funds: {idx.sum()} funds hold {per_fund[idx].sum() / per_fund.sum():.1%} of interactions")

    true_risk = t["fund_true_risk"]
    corr = np.corrcoef(true_risk, d["fund_risk"])[0, 1]
    print(ok(0.85 < corr < 0.995), f"observed fund risk vs true risk corr {corr:.3f} (informative but noisy)")
    cr = np.arange(1, 6)[cl]
    mean_gap = np.array([(np.abs(true_risk[obs[u]] - cr[u])).mean() for u in range(0, n_u, 10)]).mean()
    rand_gap = np.mean([np.abs(true_risk - cr[u]).mean() for u in range(0, n_u, 10)])
    print(ok(mean_gap < 0.75 * rand_gap), f"mean |fund true risk - user cluster risk| over picks {mean_gap:.2f} vs {rand_gap:.2f} if each user's funds were random")
    pick = [np.mean([true_risk[obs[u]].mean() for u in np.where(cl == c)[0][:300]]) for c in range(5)]
    for c in range(5):
        print(f"   cluster {c} ({t['cluster_names'][c]:<24}) mean pick risk {pick[c]:.2f}")
    print(ok(pick[4] - pick[0] >= 2.0 and all(np.diff(pick) > 0)), f"clusters separate monotonically by risk (aggressive - conservative = {pick[4] - pick[0]:.2f})")
    print(f"   suitability: share of picks with fund risk_level <= user risk_level: {np.mean([(d['fund_risk'][obs[u]] <= risk[u]).mean() for u in range(0, n_u, 10)]):.1%} (tolerance 0), "
          f"<= +1: {np.mean([(d['fund_risk'][obs[u]] <= risk[u] + 1).mean() for u in range(0, n_u, 10)]):.1%}")

    # Recoverability: hide one interaction per user, rank the rest.
    rng = np.random.default_rng(0)
    held = np.array([rng.choice(np.where(obs[u])[0]) for u in range(n_u)])
    Rt = R.copy()
    Rt[np.arange(n_u), held] = 0
    pop = np.tile((Rt > 0).sum(0).astype(np.float64), (n_u, 1))
    B = (Rt > 0).astype(np.float64)
    sim = B.T @ B
    nrm = np.sqrt(np.diag(sim))
    sim = sim / np.outer(nrm, nrm)
    np.fill_diagonal(sim, 0)
    cf = B @ sim
    appeal = np.log(t["cluster_appeal"][cl] + 1e-9) * AFFINITY_BETA + np.log(t["fund_pop_weight"])[None, :] + TASTE_GAMMA * (t["user_taste"] @ t["fund_taste"].T)
    h_pop, h_cf, h_or = hit_at_10(pop, Rt, held), hit_at_10(cf, Rt, held), hit_at_10(appeal, Rt, held)
    print(ok(h_or > h_cf > h_pop), f"hit@10 on one hidden interaction: popularity {h_pop:.3f} < item-CF {h_cf:.3f} < oracle (sees truth) {h_or:.3f}")

    a = generate(SEED)
    digest = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]
    print(ok(digest(a["R"]) == digest(R)), f"regenerating with seed {SEED} reproduces R exactly ({digest(R)})")


if __name__ == "__main__":
    main()
