## Evaluation

**Protocol and why it follows Dacrema.** Following the Dacrema standard (Ferrari Dacrema et al., 2019), we compare popularity (TopPop), well-tuned CF, well-tuned CBF and the full hybrid on the same held-out test split, using four metrics. Ferrari Dacrema et al. found that most published neural recommenders lost to simple baselines once those baselines were properly tuned. An advanced model is therefore credible only against tuned baselines on identical data. Data are generated with seed 42. Sixty funds are held out as cold, and each investor's interactions are split into train, validation and test. Every parameter was chosen on validation; no parameter was chosen on the test split, which was used only for the final comparison of 2,000 investors at k = 10 with the suitability filter on. Of these investors, 922 have a cold test fund.

**Tuned baselines.** Item-CF (C) was re-checked on a grid up to the whole catalogue. The best new setting gained less than 0.001 in validation NDCG@10, so C kept its midterm parameters. CBF was re-tuned over 162 settings (Dt), which raised its test NDCG@10 from 0.049 to 0.056, a 14% relative gain whose bootstrap interval excludes zero.

| Configuration | Precision@10 | NDCG@10 | Coverage | Cold recall@10 |
|---|---|---|---|---|
| A Popularity | 0.028 | 0.101 | 0.057 | 0.000 |
| C Item-CF (tuned) | 0.033 | 0.125 | 0.525 | 0.000 |
| D CBF (Phase 1 settings) | 0.017 | 0.049 | 0.995 | 0.091 |
| Dt CBF (tuned) | 0.018 | 0.056 | 0.990 | 0.097 |
| E Phase 1 hybrid | 0.034 | 0.127 | 0.682 | 0.032 |
| **F MF + mapping** | **0.039** | **0.138** | 0.438 | 0.094 |
| Random list | 0.007 | 0.019 | 0.998 | 0.028 |

*Table 1. Test split, 2,000 investors, k = 10, suitability filter on. Cold recall is averaged over the 922 investors with a cold test fund.*

![Figure 1. Accuracy, cold-fund recall and coverage on the test split.](../../results/figures/phase2_comparison.png)

**Results.** F is the most accurate model. Against the Phase 1 hybrid, NDCG@10 rises by 0.011 (95% paired-bootstrap interval +0.006 to +0.016; 2,000 resamples) and precision by 0.005. Both intervals exclude zero, as they do against item-CF. Cold recall nearly triples, from 0.032 to 0.094 (+0.062, interval +0.043 to +0.080). Against tuned CBF, F's cold recall differs by −0.003 (interval −0.024 to +0.017). F therefore matches CBF on cold funds while being more than twice as accurate overall. Its cost is coverage: 0.438 against 0.682. Ablations show where the gain comes from. Without the mapping, cold recall falls to zero; with a nearest-neighbour mapping instead, it falls to 0.028, the random level.

![Figure 2. NDCG@10 by user segment.](../../results/figures/phase2_segments.png)

**Segments.** F has the highest NDCG@10 in every segment (Figure 2). Its margin over the Phase 1 hybrid is larger for heavy investors (0.151 against 0.137) than for light ones (0.122 against 0.114), and largest for conservative investors (0.147 against 0.125). The cold-start gain is uneven. Cold recall is 0.170 for conservative investors but only 0.008 for aggressive ones, for whom tuned CBF reaches 0.053.

**Robustness.** We re-drew the cold funds and the split under four more seeds, with parameters frozen. F beat the Phase 1 hybrid on NDCG in all five splits (by 0.009 to 0.021) and on cold recall in all five. F minus tuned CBF on cold recall ranged from −0.031 to +0.014.
