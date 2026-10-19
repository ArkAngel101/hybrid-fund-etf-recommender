# Evaluation Plan

## Configurations compared

| Config | Method | Purpose |
|---|---|---|
| A | Popularity baseline | Lower bound; exposes popularity bias |
| B | Item-based CF, plain cosine | Shows effect of unadjusted similarity |
| C | Item-based CF, IUF-weighted adjusted cosine | Tests the similarity design choice |
| D | CBF only | Cold-start strength; over-specialization risk |
| E | Hybrid (switching, then cascade) + suitability filter | Full proposed system |

All configurations run on **identical splits** and the **same fixed sample of ~2,000 test users**.

## Metrics

| Metric | Measures |
|---|---|
| Precision@10, Recall@10, NDCG@10 | Accuracy and ranking quality |
| Catalog coverage | Share of catalog ever recommended |
| Novelty | Mean item self-information |
| Cold-fund recall | Recall on the ~60 cold-start funds, reported separately |

Top-N ranking metrics replace RMSE for implicit data (Cremonesi et al., 2010; Herlocker et al., 2004).

Metrics are computed in batches on a fixed random sample of ~2,000 test users so all configurations and sweeps run in reasonable time in Colab. **Report the sample size and seed.**

## Tuning protocol

- `k`, shrinkage and switching threshold are tuned on the **validation set only**.
- The **test set is used once**, for the final results.

## Required breakdowns and sweeps

- Per-activity-level breakdown (CF accuracy by user activity level) for the sparsity analysis.
- Sensitivity sweep over neighborhood size `k` and switching threshold.
- Plots for every table that goes into the report.

## Failure-mode interpretation (Khushi audits, Jiahe supplies results)

| Failure mode | Evidence |
|---|---|
| Popularity bias | Baseline (A) and plain CF (B): coverage, novelty |
| Sparsity | CF accuracy by user activity level |
| Cold start | Cold-fund recall for CF vs. CBF vs. hybrid |
| Over-specialization | Coverage and novelty for CBF vs. hybrid |
