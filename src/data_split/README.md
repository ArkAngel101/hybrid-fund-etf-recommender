# data_split: Guanglei

Experimental setup: cold-start holdout, per-user split, data sanity plots.

**Produces:** `R_train`, `R_val`, `R_test` (10000 × 600, float32), `cold_flags` (600, bool)
**Consumes:** `R`, `risk_level` (see `docs/data_contract.md`)

Files:
- `splits.py`: `make_cold_flags`, `split_per_user`
- `sanity_plots.py`: sparsity, popularity distribution, cluster structure (saves to `results/figures/`)

Publish a quick temporary split early so teammates can start.
