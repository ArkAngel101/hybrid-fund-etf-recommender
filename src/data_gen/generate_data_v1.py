"""Generate the shared synthetic fund dataset, data_v1 (numpy only, fully seeded).

    python src/data_gen/generate_data_v1.py            # writes data/data_v1*.npz + fund_attributes.csv

Writes
    data/data_v1.npz        model inputs: R, risk_level, fund_risk, fund_* attribute arrays
    data/data_v1_truth.npz  hidden structure, for CHECKING results only (never model input)
    data/fund_attributes.csv  human-readable copy of the fund attributes

World model
  * 600 funds in 21 categories (cash, bonds, allocation, equity, alternatives). Each category has a
    base risk 1-5; a fund's TRUE risk is that base plus noise, and the OBSERVED fund risk_level is a
    noisy rounding of it. So fund features are informative about the latent structure but imperfect.
  * 22 broad index funds get the top popularity ranks, low expense ratios and a flatter appeal
    across investor types. The rest follow a long tail (rank ** -0.55), so popularity bias is real.
  * 5 latent investor clusters (conservative ... aggressive). Appeal of a fund to a cluster falls off
    with the distance between the fund's true risk and the cluster's risk. Users also carry a small
    personal taste vector over fund categories, so CF has structure beyond the cluster.
  * Each user picks 8-15 funds (Plackett-Luce via Gumbel top-k on that appeal). Each pick becomes a
    holding / purchase / watchlist add; better-fitting picks are more often holdings. R stores the
    position weight: holding 1.0 > purchase 0.7 > watchlist add 0.4.
  * Observed user risk_level = true cluster + 1, flipped by +-1 for 15% of users (questionnaire noise).
Cold-start funds are NOT marked here: every fund has interactions in R, and the split utility
(Guanglei) chooses which ~60 are held out.
"""
import csv
from pathlib import Path

import numpy as np

SEED = 42
N_USERS, N_FUNDS, D_TASTE = 10_000, 600, 4

CLUSTER_NAMES = ["conservative", "moderately conservative", "balanced", "growth", "aggressive"]
CLUSTER_SHARE = [0.20, 0.25, 0.25, 0.20, 0.10]
RISK_FLIP_PROB = 0.15

ASSET_CLASSES = ["cash", "bond", "equity", "allocation", "alternative"]
REGIONS = ["US", "Developed ex-US", "Emerging Markets", "Global"]
VEHICLES = ["mutual fund", "ETF"]

# (category, asset class, base risk, share of catalog, index-fund quota)
CATEGORIES = [
    ("Money Market", 0, 1.0, 0.03, 1),
    ("Short-Term Government Bond", 1, 1.0, 0.05, 1),
    ("Municipal Bond", 1, 1.5, 0.03, 0),
    ("Intermediate Core Bond", 1, 2.0, 0.07, 3),
    ("Corporate Bond", 1, 2.0, 0.05, 0),
    ("High Yield Bond", 1, 3.5, 0.04, 0),
    ("Conservative Allocation", 3, 2.0, 0.04, 0),
    ("Moderate Allocation", 3, 3.0, 0.05, 0),
    ("Target-Date", 3, 3.0, 0.04, 3),
    ("Aggressive Allocation", 3, 4.0, 0.03, 0),
    ("Dividend & Income Equity", 2, 2.5, 0.04, 0),
    ("Large Value", 2, 3.0, 0.06, 1),
    ("Large Blend", 2, 3.0, 0.08, 6),
    ("Large Growth", 2, 4.0, 0.07, 2),
    ("Mid Cap", 2, 4.0, 0.05, 1),
    ("Small Cap", 2, 4.5, 0.05, 1),
    ("Foreign Developed Equity", 2, 3.5, 0.06, 2),
    ("Emerging Markets Equity", 2, 5.0, 0.05, 1),
    ("Sector: Technology", 2, 5.0, 0.04, 0),
    ("Real Estate", 4, 3.5, 0.03, 0),
    ("Commodities", 4, 4.5, 0.03, 0),
]
EXPENSE_BASE = {0: 0.25, 1: 0.45, 2: 0.70, 3: 0.65, 4: 0.75}   # % per year, mutual-fund level
HOLDING, PURCHASE, WATCHLIST = 1.0, 0.7, 0.4
N_PER_USER = np.arange(8, 16)
N_PER_USER_P = np.array([0.18, 0.16, 0.15, 0.13, 0.12, 0.10, 0.09, 0.07])

AFFINITY_SIGMA = 0.9     # how fast a cluster's appeal falls off with risk distance
AFFINITY_BETA = 3.5      # weight of risk match in the choice
POP_ALPHA = 0.55         # long-tail exponent
TASTE_GAMMA = 0.5        # weight of the personal category taste


def _largest_remainder(shares, total):
    raw = np.asarray(shares, dtype=float) / np.sum(shares) * total
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: total - counts.sum()]:
        counts[i] += 1
    return counts


def make_funds(rng):
    """Fund attributes (observed) and hidden fund structure."""
    counts = _largest_remainder([c[3] for c in CATEGORIES], N_FUNDS)
    cat = np.repeat(np.arange(len(CATEGORIES)), counts)
    asset = np.array([CATEGORIES[c][1] for c in cat])
    base_risk = np.array([CATEGORIES[c][2] for c in cat])

    is_index = np.zeros(N_FUNDS, dtype=bool)
    for ci, (_, _, _, _, quota) in enumerate(CATEGORIES):
        members = np.where(cat == ci)[0]
        if quota:
            is_index[rng.choice(members, min(quota, len(members)), replace=False)] = True

    true_risk = np.clip(base_risk + rng.normal(0, 0.4, N_FUNDS), 1.0, 5.0)
    risk_level = np.clip(np.rint(true_risk + rng.normal(0, 0.35, N_FUNDS)), 1, 5).astype(np.int8)

    vehicle = (rng.random(N_FUNDS) < np.where(is_index, 0.8, 0.45)).astype(np.int8)    # 1 = ETF
    expense = np.array([EXPENSE_BASE[a] for a in asset]) * np.where(vehicle == 1, 0.55, 1.0)
    expense = expense * np.exp(rng.normal(0, 0.35, N_FUNDS))
    expense = np.where(is_index, rng.uniform(0.03, 0.10, N_FUNDS) * np.where(vehicle == 1, 1.0, 1.4), expense)
    expense = np.clip(expense, 0.02, 1.9).astype(np.float32)

    region = np.zeros(N_FUNDS, dtype=np.int8)                                           # US
    for i in range(N_FUNDS):
        name = CATEGORIES[cat[i]][0]
        if name == "Foreign Developed Equity":
            region[i] = 1
        elif name == "Emerging Markets Equity":
            region[i] = 2
        elif name == "Commodities":
            region[i] = 3
        elif rng.random() < 0.2:
            region[i] = 3

    order = rng.permutation(N_FUNDS)                       # popularity ranks: index funds first
    idx_funds = [f for f in order if is_index[f]]
    other = [f for f in order if not is_index[f]]
    rank = np.empty(N_FUNDS)
    rank[idx_funds + other] = np.arange(1, N_FUNDS + 1)
    pop_weight = rank ** -POP_ALPHA

    cat_embed = rng.normal(0, 1, (len(CATEGORIES), D_TASTE))
    V = 0.8 * cat_embed[cat] + 0.4 * rng.normal(0, 1, (N_FUNDS, D_TASTE))

    attrs = {"asset_class": asset.astype(np.int8), "category": cat.astype(np.int16), "region": region,
             "vehicle": vehicle, "expense_ratio": expense, "risk_level": risk_level,
             "is_index_fund": is_index.astype(np.int8)}
    hidden = {"fund_true_risk": true_risk.astype(np.float32), "fund_pop_weight": pop_weight.astype(np.float32),
              "fund_taste": V.astype(np.float32)}
    return attrs, hidden


def make_users(rng):
    sizes = _largest_remainder(CLUSTER_SHARE, N_USERS)
    cluster = rng.permutation(np.repeat(np.arange(len(CLUSTER_SHARE)), sizes))
    risk = cluster + 1
    flip = rng.random(N_USERS) < RISK_FLIP_PROB
    step = rng.choice([-1, 1], N_USERS)
    risk_level = np.clip(np.where(flip, risk + step, risk), 1, 5).astype(np.int8)
    U = rng.normal(0, 1, (N_USERS, D_TASTE))
    return cluster.astype(np.int8), risk_level, U.astype(np.float32)


def make_interactions(rng, cluster, U, attrs, hidden):
    n_clusters = len(CLUSTER_SHARE)
    cluster_risk = np.arange(1, n_clusters + 1, dtype=float)
    A = np.exp(-((hidden["fund_true_risk"][None, :] - cluster_risk[:, None]) ** 2) / (2 * AFFINITY_SIGMA ** 2))
    flat = attrs["is_index_fund"].astype(bool)
    A[:, flat] = 0.5 * A[:, flat] + 0.5                       # index funds appeal broadly
    log_pop = np.log(hidden["fund_pop_weight"])

    counts = rng.choice(N_PER_USER, size=N_USERS, p=N_PER_USER_P)
    R = np.zeros((N_USERS, N_FUNDS), dtype=np.float32)
    for start in range(0, N_USERS, 2000):
        sl = slice(start, min(start + 2000, N_USERS))
        logit = (AFFINITY_BETA * np.log(A[cluster[sl]] + 1e-9) + log_pop[None, :]
                 + TASTE_GAMMA * (U[sl] @ hidden["fund_taste"].T))
        score = logit + rng.gumbel(size=logit.shape)
        order = np.argsort(-score, axis=1)
        for r, u in enumerate(range(sl.start, sl.stop)):
            n = counts[u]
            picks = order[r, :n]
            q = 1.0 - np.arange(n) / max(n - 1, 1)           # best-fitting pick = 1
            p_hold = 0.2 + 0.4 * q
            draw = rng.random(n)
            w = np.where(draw < p_hold, HOLDING, np.where(draw < p_hold + 0.4, PURCHASE, WATCHLIST))
            R[u, picks] = w
    return R, A.astype(np.float32)


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    attrs, hidden = make_funds(rng)
    cluster, risk_level, U = make_users(rng)
    R, A = make_interactions(rng, cluster, U, attrs, hidden)
    return {"R": R, "risk_level": risk_level, "attrs": attrs, "hidden": hidden,
            "cluster": cluster, "U": U, "A": A, "seed": seed}


def save(data, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    a = data["attrs"]
    cat_names = np.array([c[0] for c in CATEGORIES])
    fund_ids = np.arange(N_FUNDS)
    fund_names = np.array([f"FUND-{i + 1:04d}" for i in fund_ids])
    np.savez_compressed(
        out / "data_v1.npz",
        R=data["R"], risk_level=data["risk_level"], fund_risk=a["risk_level"],
        fund_id=fund_ids, fund_name=fund_names,
        fund_asset_class=a["asset_class"], fund_category=a["category"], fund_region=a["region"],
        fund_vehicle=a["vehicle"], fund_expense_ratio=a["expense_ratio"], fund_risk_level=a["risk_level"],
        fund_is_index_fund=a["is_index_fund"],
        asset_class_names=np.array(ASSET_CLASSES), category_names=cat_names,
        region_names=np.array(REGIONS), vehicle_names=np.array(VEHICLES),
        seed=np.int64(data["seed"]),
    )
    np.savez_compressed(
        out / "data_v1_truth.npz",
        user_cluster=data["cluster"], cluster_names=np.array(CLUSTER_NAMES),
        cluster_appeal=data["A"], user_taste=data["U"], **data["hidden"],
        seed=np.int64(data["seed"]),
    )
    with open(out / "fund_attributes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["fund_id", "fund_name", "vehicle", "asset_class", "category", "region",
                     "expense_ratio_pct", "risk_level", "is_index_fund"])
        for i in fund_ids:
            wr.writerow([i, fund_names[i], VEHICLES[a["vehicle"][i]], ASSET_CLASSES[a["asset_class"][i]],
                         cat_names[a["category"][i]], REGIONS[a["region"][i]],
                         f"{a['expense_ratio'][i]:.3f}", int(a["risk_level"][i]), int(a["is_index_fund"][i])])


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2]
    d = generate()
    save(d, here / "data")
    print("wrote", here / "data", "| R", d["R"].shape, "nnz/user mean", (d["R"] > 0).sum(1).mean())
