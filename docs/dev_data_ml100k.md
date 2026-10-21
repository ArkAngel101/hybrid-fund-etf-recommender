# Dev data: MovieLens 100k (temporary stand-in)

> **Update:** the synthetic fund dataset now exists as `data/data_v1.npz` (see `data/README.md`). ml-100k remains only as an optional cross-check.

The project needs a synthetic fund dataset (10,000 users × 600 funds, risk clusters, cold-start funds, ground truth). That data does not exist yet, and ml-100k (from the course) is the wrong domain and shape. Bijay's engines are developed against ml-100k **only so the code can run and be tested**. Numbers from it say nothing about the final results.

## How ml-100k is mapped (`src/engines/dev_data_ml100k.py`)

| Contract array | Stand-in |
|---|---|
| `R` (943 × 1682) | ratings 5/4/3 → 1.0/0.7/0.4 (ratings 1–2 dropped); density about 5.2% |
| `F` | 19 genre flags + scaled release year + scaled fund risk |
| `fund_risk` | 1–3 from a hand-made genre risk table (arbitrary) |
| `user_risk` | terciles of the mean fund risk of the user's train positives |
| `cold_flags` | 10% of movies at random; their interactions are removed from train |
| `R_train/R_val/R_test` | per-user random 60/20/20 split of positives (temporary) |

ml-100k is not redistributable and lives outside the repo (`ML100K_DIR` env var, or a sibling `ml-100k/` folder).

## When the real data arrives (or if we keep ml-100k)

The engines only use the contract arrays, so nothing in `cf.py`, `cbf.py`, `hybrid.py`, `suitability.py` or `tuning.py` changes. To switch:
1. Write a loader that returns the same dict keys as `build_dev_dataset()`: `R_train, R_val, R_test, cold_flags, F, user_risk, fund_risk` (plus optional `recency_train`). Guanglei's split and Khushi's `F` replace the stand-ins.
2. Point `scripts/run_engines_dev.py` at it.
3. Re-run `python tests/test_engines.py`, then re-tune on the new validation split (`k` grid, shrinkage grid, `min_interactions` and `cbf_weight` depend on the data).
4. Settle the open items: risk scale and `tolerance`, position weights, whether timestamps exist for the profile decay.

If the team decides to keep ml-100k, the weaknesses to state in the report are: movie domain, genre-only features, arbitrary risk, no ground truth.
