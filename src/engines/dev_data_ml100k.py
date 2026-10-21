"""TEMPORARY dev-data adapter: MovieLens 100k -> the project's data-contract arrays.

The real project data is a synthetic fund/user dataset (see docs/data_contract.md) that does not
exist yet. Until it does, this adapter lets the engines run on ml-100k. Everything here is a
stand-in; when the shared data arrives, replace build_dev_dataset() with a loader that returns the
same dict keys (the engines themselves do not depend on this file).

Mapping ("funds" = movies, "users" = users):
  R            ratings >= 3 become implicit position weights {5: 1.0, 4: 0.7, 3: 0.4};
               ratings 1-2 are dropped (stand-in for holdings > purchases > watchlist adds)
  F            19 genre flags + scaled release year + scaled fund risk (stand-in for fund features)
  fund_risk    1-3 from a hand-made genre risk table (stand-in for the fund risk level)
  user_risk    1-3 terciles of the mean fund risk in the user's TRAIN positives (inferred risk profile)
  cold_flags   ~cold_frac of movies chosen at random; their interactions are removed from train
  splits       per-user holdout of positives into train / val / test (temporary; Guanglei's utility
               replaces this)
ml-100k is not redistributable: keep it outside the repo and point to it with ML100K_DIR.
"""
import os
from pathlib import Path

import numpy as np

POS_WEIGHTS = {5: 1.0, 4: 0.7, 3: 0.4}

GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
          "Romance", "Sci-Fi", "Thriller", "War", "Western"]
_GENRE_RISK = {  # 1 = low risk, 2 = medium, 3 = high (arbitrary dev stand-in)
    "Animation": 1, "Children's": 1, "Documentary": 1, "Musical": 1, "Comedy": 1,
    "Drama": 2, "Romance": 2, "Adventure": 2, "Fantasy": 2, "unknown": 2, "Western": 2,
    "Action": 3, "Thriller": 3, "Horror": 3, "Crime": 3, "Sci-Fi": 3, "War": 3,
    "Mystery": 3, "Film-Noir": 3,
}


def _default_dir():
    env = os.environ.get("ML100K_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "ml-100k"
        if cand.is_dir():
            return cand
        cand = parent.parent / "ml-100k"
        if cand.is_dir():
            return cand
    raise FileNotFoundError("ml-100k not found; set ML100K_DIR")


def load_ml100k(path=None):
    """Raw ml-100k arrays: ratings (943, 1682) with 0 = missing, timestamps, item genres/year, users."""
    d = Path(path) if path else _default_dir()
    data = np.loadtxt(d / "u.data", dtype=np.int64)
    n_users, n_items = data[:, 0].max(), data[:, 1].max()
    ratings = np.zeros((n_users, n_items), dtype=np.float32)
    stamps = np.zeros((n_users, n_items), dtype=np.float64)
    ratings[data[:, 0] - 1, data[:, 1] - 1] = data[:, 2]
    stamps[data[:, 0] - 1, data[:, 1] - 1] = data[:, 3]

    genres = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    years = np.full(n_items, np.nan, dtype=np.float32)
    with open(d / "u.item", encoding="latin-1") as fh:
        for line in fh:
            p = line.rstrip("\n").split("|")
            i = int(p[0]) - 1
            genres[i] = np.array(p[5:5 + len(GENRES)], dtype=np.float32)
            date = p[2]
            if date:
                years[i] = float(date[-4:])
    years = np.where(np.isnan(years), np.nanmedian(years), years).astype(np.float32)
    return {"ratings": ratings, "timestamps": stamps, "genres": genres, "years": years}


def _fund_risk_from_genres(genres):
    table = np.array([_GENRE_RISK[g] for g in GENRES], dtype=np.float32)
    n_g = np.maximum(genres.sum(axis=1), 1)
    return np.clip(np.rint((genres @ table) / n_g), 1, 3).astype(np.int64)


def _terciles(x):
    lo, hi = np.quantile(x, [1 / 3, 2 / 3])
    return np.where(x <= lo, 1, np.where(x <= hi, 2, 3)).astype(np.int64)


def build_dev_dataset(path=None, seed=42, cold_frac=0.1, val_frac=0.2, test_frac=0.2):
    """Return a dict with the data-contract arrays built from ml-100k.

    Keys: R, R_train, R_val, R_test, cold_flags, F, user_risk, fund_risk, recency_train, seed.
    """
    raw = load_ml100k(path)
    rng = np.random.default_rng(seed)
    ratings = raw["ratings"]
    n_users, n_funds = ratings.shape

    R = np.zeros_like(ratings)
    for stars, wgt in POS_WEIGHTS.items():
        R[ratings == stars] = wgt

    cold_flags = np.zeros(n_funds, dtype=bool)
    cold_flags[rng.choice(n_funds, int(round(cold_frac * n_funds)), replace=False)] = True

    R_train = np.zeros_like(R)
    R_val = np.zeros_like(R)
    R_test = np.zeros_like(R)
    for u in range(n_users):
        warm = np.where((R[u] > 0) & ~cold_flags)[0]
        warm = rng.permutation(warm)
        n = len(warm)
        n_test = int(round(test_frac * n))
        n_val = int(round(val_frac * n))
        while n - n_test - n_val < 1 and (n_test + n_val) > 0:   # keep >= 1 train item
            if n_val >= n_test:
                n_val -= 1
            else:
                n_test -= 1
        te, va, tr = warm[:n_test], warm[n_test:n_test + n_val], warm[n_test + n_val:]
        R_test[u, te], R_val[u, va], R_train[u, tr] = R[u, te], R[u, va], R[u, tr]
        cold_items = np.where((R[u] > 0) & cold_flags)[0]            # cold funds: val/test only
        to_val = rng.random(len(cold_items)) < 0.5
        R_val[u, cold_items[to_val]] = R[u, cold_items[to_val]]
        R_test[u, cold_items[~to_val]] = R[u, cold_items[~to_val]]

    fund_risk = _fund_risk_from_genres(raw["genres"])
    mean_risk = np.where(R_train > 0, fund_risk[None, :], 0).sum(axis=1) / np.maximum(
        (R_train > 0).sum(axis=1), 1)
    user_risk = _terciles(mean_risk)

    yr = raw["years"]
    yr_scaled = (yr - yr.min()) / max(yr.max() - yr.min(), 1)
    F = np.hstack([raw["genres"], yr_scaled[:, None], ((fund_risk - 1) / 2.0)[:, None]]).astype(np.float32)

    recency_train = np.where(R_train > 0, raw["timestamps"], 0.0)
    return {"R": R, "R_train": R_train, "R_val": R_val, "R_test": R_test, "cold_flags": cold_flags,
            "F": F, "user_risk": user_risk, "fund_risk": fund_risk,
            "recency_train": recency_train, "seed": seed}
