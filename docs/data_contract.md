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
| `fund_attributes` | 600 rows | table / dict of arrays | Raw fund details: type, category, region, expense ratio, risk level | Shared data |
| `risk_level` | (10000,) | int | Risk level of each user | Shared data |
| `R_train`, `R_val`, `R_test` | (10000, 600) | float32 | Per-user holdout splits of `R` | Guanglei |
| `cold_flags` | (600,) | bool | `True` for cold-start funds (no train interactions) | Guanglei |
| `F` | (600, d) | float32 | Fund feature matrix (encoded + scaled) | Khushi |
| `scores_*` | (10000, 600) | float32 | Score matrix from any recommender; same shape as `R_train` | Everyone |

Score matrices: higher = more recommended. Engines return scores for **all** funds; masking already-held funds and applying the suitability filter happen in the top-K step.

## Conventions

- **Rows = users, columns = funds.** Row/column indices are stable across all arrays.
- **Dtype:** `float32` throughout to keep Colab memory small.
- **Seed:** `SEED = TBD` (agree in Phase 1; record it here). Evaluation sample: about 2,000 test users, fixed seed, report both.
- **File naming:** `data_v1.npz` (or agreed format, TBD) in `data/`. Truth file: `data_v1_truth.npz`, used only for checking.
- **Tuning:** `k`, shrinkage and switching threshold use `R_val` only. `R_test` is used once for final results.

## Open items to agree in Phase 1

- [ ] Final value of `SEED`
- [ ] Data file format and exact file names
- [ ] Exact columns/keys in `fund_attributes`
- [ ] Interaction weights for holdings / purchases / watchlist adds
- [ ] Switching threshold search grid and `k` grid
- [ ] Risk scale for `user_risk` / `fund_risk` (integer, higher = riskier?) and the suitability rule (`fund_risk <= user_risk + tolerance`; default tolerance 0)
- [ ] Is there a timestamp/recency array for the profile decay? (default: decay by interaction strength rank)
