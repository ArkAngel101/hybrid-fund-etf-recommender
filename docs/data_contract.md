# Data Contract

Every module is a machine with a plug. If the plugs match, we build in parallel and connect later. **Do not change names, shapes or meanings without telling the whole team.**

## Shared dataset (provided on day 1)

10,000 users × 600 funds, generated with a fixed seed so everyone has identical data.

- About 8–15 funds per user (roughly 1.5–2.5% density).
- 4–5 latent risk-profile clusters (e.g. conservative, balanced, growth).
- Long-tailed fund popularity.
- About 60 cold-start funds (10% of catalog) with no training interactions.
- Fund features aligned with the latent structure, plus noise.

The **true clusters and hidden factors** come in a separate file for checking results only. **Nobody uses them as model input.**

If the data changes, it becomes `data_v2` and everyone is told.

## Arrays

| Name | Shape | Dtype | Meaning | Produced by |
|---|---|---|---|---|
| `R` | (10000, 600) | float32 | Implicit user–fund interaction (position-weighted: holdings > purchases > watchlist adds) | Shared data |
| `fund_attributes` | 600 rows | dict of arrays | Raw fund details: vehicle, asset class, category, region, expense ratio, risk level, index-fund flag (keys listed in `data/README.md`) | Shared data |
| `fund_risk` | (600,) | int | Fund risk level 1-5, same scale as `risk_level` (higher = riskier) | Shared data |
| `risk_level` | (10000,) | int | Risk level of each user, 1 (conservative) to 5 (aggressive) | Shared data |
| `R_train`, `R_val`, `R_test` | (10000, 600) | float32 | Per-user holdout splits of `R` | Guanglei |
| `cold_flags` | (600,) | bool | `True` for cold-start funds (no train interactions) | Guanglei |
| `F` | (600, d) | float32 | Fund feature matrix (encoded + scaled) | Khushi |
| `scores_*` | (10000, 600) | float32 | Score matrix from any recommender; same shape as `R_train` | Everyone |

Score matrices: higher = more recommended. Engines return scores for **all** funds; masking already-held funds and applying the suitability filter happen in the top-K step.

## Conventions

- **Rows = users, columns = funds.** Row/column indices are stable across all arrays.
- **Dtype:** `float32` throughout to keep Colab memory small.
- **Seed:** data generation uses `SEED = 42` (recorded in `data_v1.npz`). The seed for the splits and for the evaluation sample is still to be agreed; report it with every result.
- **File naming:** `data/data_v1.npz` (numpy `.npz`; load with `src/data_gen/load_data.py`). Truth file: `data/data_v1_truth.npz`, used only for checking.
- **Tuning:** `k`, shrinkage and switching threshold use `R_val` only. `R_test` is used once for final results.

## Settled by the generator (data_v1)

- [x] Data generation seed: 42
- [x] File format and names: `data/data_v1.npz`, `data/data_v1_truth.npz`, `data/fund_attributes.csv`
- [x] `fund_attributes` keys: see `data/README.md`
- [x] Interaction weights: holding 1.0, purchase 0.7, watchlist add 0.4
- [x] Risk scale: integer 1-5 for both `risk_level` (users) and `fund_risk` (funds), higher = riskier
- [x] Recency: there is no timestamp array; profile decay uses interaction-strength rank

## Open items for the team

- [ ] Seed for the splits and for the ~2,000-user evaluation sample
- [ ] Per-user holdout: floor or round (with 8-15 funds per user this changes the realized split)
- [ ] How the ~60 cold-start funds are chosen (uniform vs stratified by risk and popularity; the 22 index funds hold 26% of interactions, so a uniform draw can swing cold-start results)
- [ ] Suitability rule and tolerance (`fund_risk <= user_risk + tolerance`; default 0). In data_v1, 73% of picks satisfy it at tolerance 0 and 95% at tolerance 1
- [ ] Switching threshold search grid and `k` grid
- [ ] Popularity baseline: count users per fund (current) or sum the weighted signal
