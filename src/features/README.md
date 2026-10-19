# features: Khushi

Fund feature matrix, popularity baseline, failure-mode audit.

**Produces:** `F` (600 × d, float32), `scores_popularity` (10000 × 600, float32)
**Consumes:** `fund_attributes`, `R_train` (see `docs/data_contract.md`)

Files:
- `fund_features.py`: `build_feature_matrix`
- `popularity.py`: `popularity_scores` (Config A)
- `failure_audit.py`: helpers for the failure-mode audit (popularity bias, sparsity, cold start, over-specialization)

Bijay's CBF engine depends on `F`: publish the feature table early.
