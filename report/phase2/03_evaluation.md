## Evaluation

**Protocol.** The Phase 1 protocol is unchanged: the synthetic data_v1 set (10,000 investors, 600 funds, seed 42), with 60 funds held out as cold (no training interactions) and a per-investor train/validation/test split. Every parameter was chosen on validation. The test split was read once, for a fixed sample of 2,000 investors at k = 10; 922 of them have a cold fund among their test items. We report results with the strict suitability filter on, because that is the deployed system. Unfiltered results agree and are in the notebook.

**Baselines are tuned, not strawmen.** Item-CF (C) was re-checked on a wider grid, up to the whole catalogue; the best new setting gained less than 0.001 in validation NDCG@10, so C keeps its midterm parameters. CBF ran on defaults in Phase 1. It was re-tuned over 162 combinations of feature weights, profile aggregation and similarity (Dt). The chosen setting raised its test NDCG@10 from 0.049 to 0.056, a 14% relative gain whose bootstrap interval excludes zero.

| Configuration | Precision@10 | NDCG@10 | Coverage | Cold recall@10 |
|---|---|---|---|---|
| A Popularity | 0.028 | 0.101 | 0.057 | 0.000 |
| C Item-CF (tuned) | 0.033 | 0.125 | 0.525 | 0.000 |
| D CBF (Phase 1 settings) | 0.017 | 0.049 | 0.995 | 0.091 |
| Dt CBF (tuned) | 0.018 | 0.056 | 0.990 | 0.097 |
| E Phase 1 hybrid | 0.034 | 0.127 | 0.682 | 0.032 |
| **F MF + mapping** | **0.039** | **0.138** | 0.438 | 0.094 |
| Random list | 0.007 | 0.019 | 0.998 | 0.028 |

*Test split, 2,000 investors, k = 10, suitability filter on. Cold recall is averaged over the 922 investors with a cold test fund.*

**Results.** Config F is the most accurate model. Against the Phase 1 hybrid, NDCG@10 rises by 0.011 (95% paired-bootstrap interval +0.006 to +0.016; 2,000 resamples) and precision by 0.005. Both intervals exclude zero, as they do against item-CF. Cold-fund recall nearly triples, from 0.032, barely above a random list, to 0.094 (+0.062, interval +0.043 to +0.080).

Against content-based filtering, the picture is more modest. F's cold recall is within noise of tuned CBF: the difference is −0.003, with an interval of −0.024 to +0.017. F does not beat CBF on cold funds. It matches it while being more than twice as accurate overall. F's cost is reach: its catalogue coverage of 0.438 is lower than the hybrid's 0.682.

**Ablations** show where the gain comes from. Without the mapping, cold recall falls to zero and NDCG to 0.130. Replacing the ridge mapping with a nearest-neighbour average keeps NDCG at 0.132 but cuts cold recall to 0.028, the level of a random list. The per-fund blend (K = 100) leaves NDCG and cold recall unchanged and lowers coverage slightly, to 0.417.

**Robustness.** We re-drew the 60 cold funds and the split under four more seeds, keeping all parameters frozen. F beat the Phase 1 hybrid on NDCG in all five splits (by 0.009 to 0.021) and on cold recall in all five. Against tuned CBF, F's cold recall ranged from −0.031 to +0.014, consistent with matching rather than beating it.
