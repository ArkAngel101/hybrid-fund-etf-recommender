# evaluation: Jiahe

Metrics, experiment runner, breakdowns, sweeps, plots.

**Produces:** result tables (`results/tables/`) and figures (`results/figures/`)
**Consumes:** score matrices, `R_train`/`R_val`/`R_test`, `cold_flags`

Files:
- `metrics.py`: Precision@10, Recall@10, NDCG@10, catalog coverage, novelty, cold-fund recall
- `runner.py`: Configs A–E on identical splits, batched, fixed ~2,000-user sample
- `breakdowns.py`: per-activity-level breakdown, sensitivity sweeps (`k`, switching threshold)
- `plots.py`: result plots

Test with the popularity baseline and random recommendations until real engines arrive. Report the sample size and seed.
