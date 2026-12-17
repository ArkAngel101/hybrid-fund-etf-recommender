# A Hybrid Mutual Fund and ETF Recommender, Phase 2: Fixing Cold Start

AAI 6650 Recommender Systems, Final Capstone, Group A
Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao

Implementation notebook (Google Colab): PASTE-COLAB-LINK-HERE

## Executive Summary

We built a mutual fund and ETF recommender for a retail brokerage app. It serves 10,000 retail investors, each with a five-level risk profile, from a catalogue of 600 funds. Sixty of those funds are new, with no interaction history. The business objective is to raise engagement with suitable funds while never showing an unsuitable one. All data are synthetic. Phase 1's dominant failure mode was cold start: its hybrid gave new funds a placeholder score, which left cold-fund recall at 0.032, barely above a random list (0.028).

Phase 2's advanced technique, Config F, is a hybrid. Matrix factorisation learns from interactions, and a mapping learned from fund attributes (Gantner et al., 2010) gives new funds a real collaborative score. We compared it with tuned baselines on the same test set, following Ferrari Dacrema et al. (2019). With the suitability filter on, F reached an NDCG@10 of 0.138, against 0.127 for the Phase 1 hybrid, and cold recall rose from 0.032 to 0.094. On cold funds, F's difference from tuned content-based filtering was not statistically significant: the difference is −0.003, and its interval includes zero. Catalogue coverage fell from 0.682 to 0.438. F's accuracy lead holds across five resplits and in every user segment we tested.

Scoring takes 0.02 ms per investor at p95, well inside a 100 ms end-to-end budget. The service falls back in stages, and the suitability filter never degrades. The ethics assessment covers mis-selling and the concentration of exposure on popular funds.

## System Design

**Dominant failure mode.** Phase 1 combined item-based collaborative filtering (CF) and content-based filtering (CBF) in a switching-then-cascade hybrid with a hard suitability filter (Burke, 2002). CF cannot score a fund nobody has held, so the hybrid gave each of the 60 cold funds the average CF score of its candidate list. A placeholder in the middle of the distribution almost never beats the best warm funds, so cold funds rarely reached a top-10 list.

**Advanced technique: a feature-augmented hybrid (Config F).** F combines a collaborative and a content component inside one model, a meta-level hybrid in Burke's (2002) terms. It has three steps.

1. **Factorisation.** Implicit alternating least squares (Hu et al., 2008) on the confidence-weighted interaction matrix, with confidence 1 + α·strength, learns 64-dimensional vectors for investors and warm funds.
2. **Mapping.** A ridge regression fitted on the 540 warm funds maps fund attributes (asset class, category, region, vehicle, risk, expense ratio, index status) to fund vectors (Gantner et al., 2010).
3. **Scoring.** Every fund is scored as investor vector · fund vector, so cold funds compete with warm ones on one scale. A cold fund with missing attributes is excluded, never given a placeholder.

The suitability mask is unchanged: it is applied at the top-K step, so no score can outvote it. F was tuned on validation only, under a rule fixed in advance: maximise NDCG@10, subject to cold recall at least that of the stronger CBF baseline and coverage of at least 0.40. Ten of the 72 settings qualified. The rule chose 64 factors, α = 40 and regularisation 200.

**Why this technique over simpler alternatives.** The simplest fix was the switching weight α_i = min(n_i/K, 1) from Module 11. We tested it per fund and it changed nothing, because it cannot reach cold funds: they have n_i = 0 under any K. Among the brief's other options, GRU4Rec needs ordered sessions, which holdings data lack. NCF and AutoRec learn only from interaction identifiers, so they share CF's blindness to cold funds, and well-tuned matrix factorisation matches NCF on accuracy (Rendle et al., 2020). Mapping attributes into the factor space attacks the failure mode directly, at the cost of one ridge regression.

## Evaluation

**Protocol and why it follows Dacrema.** Following the Dacrema standard (Ferrari Dacrema et al., 2019), we compare popularity (TopPop), well-tuned CF, well-tuned CBF and the full hybrid on the same held-out test split, using four metrics. Ferrari Dacrema et al. found that most published neural recommenders lost to simple baselines once those baselines were properly tuned. An advanced model is therefore credible only against tuned baselines on identical data. Sixty funds are held out as cold, and each investor's interactions are split into train, validation and test. Every parameter was chosen on validation; no parameter was chosen on the test split, which was used only for the final comparison of 2,000 investors at k = 10 with the suitability filter on. Of these investors, 922 have a cold test fund.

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

**Results.** F is the most accurate model. Against the Phase 1 hybrid, NDCG@10 rises by 0.011 (95% paired-bootstrap interval +0.006 to +0.016; 2,000 resamples) and precision by 0.005. Both intervals exclude zero, as they do against item-CF. Cold recall nearly triples, from 0.032 to 0.094 (+0.062, interval +0.043 to +0.080). Against tuned CBF, F's cold recall differs by −0.003 (interval −0.024 to +0.017), a difference that is not statistically significant, while F is more than twice as accurate overall. Its cost is coverage: 0.438 against 0.682. Ablations show where the gain comes from. Without the mapping, cold recall falls to zero; with a nearest-neighbour mapping instead, it falls to 0.028, the random level.

![Figure 2. NDCG@10 by user segment.](../../results/figures/phase2_segments.png)

**Segments.** F has the highest NDCG@10 in every segment (Figure 2). Its margin over the Phase 1 hybrid is larger for heavy investors (0.151 against 0.137) than for light ones (0.122 against 0.114), and largest for conservative investors (0.147 against 0.125). The cold-start gain is uneven. Cold recall is 0.170 for conservative investors but only 0.008 for aggressive ones, for whom tuned CBF reaches 0.053.

**Robustness.** We re-drew the cold funds and the split under four more seeds, with parameters frozen. F beat the Phase 1 hybrid on NDCG in all five splits (by 0.009 to 0.021) and on cold recall in all five. F minus tuned CBF on cold recall ranged from −0.031 to +0.014.

## Deployment Specification

**Serving architecture.** A nightly batch job fits the factorisation and the mapping. It writes investor vectors and a 600 × 64 fund matrix, in which cold funds carry mapped vectors, to an in-memory store. Per request, the service fetches the investor's vector and risk level, scores all funds with one matrix-vector product, removes funds already held, applies the suitability mask and returns the top 10 with an attribute-based explanation. A new fund gets a vector as soon as its attributes are on file, with no retraining.

**Latency budget.** The target is p95 below 100 ms end to end: 5 ms for scoring, 15 ms for feature lookup, and the rest for the gateway, rendering and network. In the notebook, scoring, masking and top-10 take 0.022 ms at p95 (item-CF: 0.043 ms), and full retraining takes 14.0 s on a laptop CPU (timings are machine-dependent).

**Fallbacks.** If scoring errors or exceeds 80 ms, the service degrades in stages: first to the Phase 1 hybrid, then to a single engine (item-CF, or tuned CBF for thin profiles), then to a popularity list. The suitability mask applies at every stage. If the risk profile cannot be read, nothing is recommended.

**Monitoring and retraining.**

| Metric | Trigger and action |
|---|---|
| Suitability violations in served lists | Any: block unsuitable items (recommend nothing if needed), page on-call; resume fallbacks only after the filter passes its checks |
| Replay NDCG@10 on last week's interactions | More than 10% below validation (0.139): retrain and re-tune |
| Weekly catalogue coverage | Below 0.40: investigate concentration |
| Impression share of the top 20 funds | Above 40%: enable diversity re-ranking |
| Cold-fund impression share | Below half their share of eligible funds: check the mapping |
| p95 latency; fallback rate | Above 100 ms, or above 1% of requests: alert |
| New funds since last re-tune | Above 10% of catalogue: refit and re-tune |

Factors refresh nightly. A full re-tune runs quarterly, or sooner when a trigger fires.

**At 10× scale** (100,000 investors, 6,000 funds), ALS cost grows roughly with the number of interactions. Retraining would move from seconds to minutes, still feasible nightly. Scoring 6,000 funds remains one small matrix-vector product. Beyond that, an approximate nearest-neighbour index would replace exhaustive scoring, with suitability applied as a pre-filter so the index cannot return unsuitable funds. Masks would be computed from risk levels on request instead of being stored. The item-CF fallback's 6,000 × 6,000 similarity matrix would need top-k sparsification. Concentration would also matter more, because recommendation-driven flows could become large enough to move small funds.

## Ethical Risk Assessment

**Risk 1: unsuitable recommendations (mis-selling).** *Mechanism.* CF learns from what similar investors hold, not from what an investor can afford to lose. A volatile sector ETF popular with aggressive investors can score highly for a cautious investor who shares a few of their holdings. The mapping adds a second path: a new, untested fund can reach a top-10 list on its first day. *Stakeholders.* Retail investors, especially novices and retirees with low risk tolerance; the brokerage, which carries the regulatory liability; and regulators. *Mitigation.* A hard suitability mask that no score can outvote; every reported result has it on. Risk questionnaires are refreshed yearly, and a stale profile triggers the "recommend nothing" fallback. Every list is logged for audit and carries an explanation and a "not personal advice" disclosure. *Regulation.* FINRA Rule 2111 (suitability) and the SEC's Regulation Best Interest (care obligation) in the United States; the MiFID II suitability and appropriateness rules (Directive 2014/65/EU, Article 25) in the European Union.

**Risk 2: concentration and conflicts of interest.** *Mechanism.* Recommending popular funds can make them more popular. F covers 0.438 of the catalogue against 0.682 for the Phase 1 hybrid. This indicates a potential exposure-concentration risk; it does not by itself establish popularity bias or less diversified portfolios, which would need exposure and portfolio data to measure. If flows did concentrate, diversification would suffer (Markowitz, 1952) and smaller funds would lose exposure. If the platform earns revenue sharing on some funds, an engagement-tuned model can learn to favour them without anyone intending it. *Stakeholders.* Investors (diversification), smaller fund issuers (exposure) and the brokerage (conflict-of-interest duties). *Mitigation.* A coverage floor of 0.40 in tuning; monitoring of coverage and top-20 impression share; a per-category cap when the 40% trigger fires; and platform commissions and revenue-sharing data are never model features (the expense ratio, a cost borne by the investor, is one). *Regulation.* Regulation Best Interest's conflict-of-interest obligation and FINRA Rule 2210 (fair and balanced communications).

**Why these mitigations are technically feasible.** Each is already implemented or is a cheap operation on outputs we already produce. The suitability mask is a vectorised comparison of fund risk with investor risk; it costs microseconds and is enforced in the evaluated code. The coverage floor is a constraint in our tuning code. A per-category cap re-ranks only ten items. Every monitored metric can be computed from serving logs with the same functions our evaluation uses.

## Limitations and Next Step

**Most significant: cold start is improved, but not beyond tuned CBF, and unevenly.** Overall, F's cold recall shows no statistically significant difference from tuned CBF's. For aggressive investors it falls to 0.008. A plausible reason is that their wider eligible set lets strong warm funds crowd cold funds out.

**Accuracy was bought with reach.** Coverage fell from 0.682 to 0.438. A less concentrated setting existed (α = 80: coverage 0.69, validation NDCG 0.130), so this was a choice, not a necessity.

**Evidence base.** The data are synthetic, so attribute signal is as strong as our generator made it. Cold recall rests on 60 funds and moves by up to 0.07 for F across resplits. The tuned CBF was added after the test set had been read for the other baselines, though its parameters were chosen on validation alone. All metrics are offline. Suitability is a coarse five-level match that ignores horizon and existing exposure.

**Next step.** We would build a graph-based recommender, LightGCN (He et al., 2020), over an investor–fund–attribute graph. Cold funds connect to warm ones through shared attribute nodes, so they receive collaborative signal through message passing rather than through one linear map. Cold recall within each risk segment would be the acceptance test.

## References

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*(4), 331–370. https://doi.org/10.1023/A:1021240730564

European Parliament & Council of the European Union. (2014). Directive 2014/65/EU on markets in financial instruments (MiFID II). *Official Journal of the European Union, L 173*, 349–496.

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. In *Proceedings of the 13th ACM Conference on Recommender Systems* (pp. 101–109). ACM. https://doi.org/10.1145/3298689.3347058

Financial Industry Regulatory Authority. (n.d.-a). *FINRA Rule 2111: Suitability*. https://www.finra.org/rules-guidance/rulebooks/finra-rules/2111

Financial Industry Regulatory Authority. (n.d.-b). *FINRA Rule 2210: Communications with the public*. https://www.finra.org/rules-guidance/rulebooks/finra-rules/2210

Gantner, Z., Drumond, L., Freudenthaler, C., Rendle, S., & Schmidt-Thieme, L. (2010). Learning attribute-to-feature mappings for cold-start recommendations. In *2010 IEEE International Conference on Data Mining* (pp. 176–185). IEEE. https://doi.org/10.1109/ICDM.2010.129

He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). LightGCN: Simplifying and powering graph convolution network for recommendation. In *Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 639–648). ACM. https://doi.org/10.1145/3397271.3401063

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91. https://doi.org/10.2307/2975974

Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020). Neural collaborative filtering vs. matrix factorization revisited. In *Proceedings of the 14th ACM Conference on Recommender Systems* (pp. 240–248). ACM. https://doi.org/10.1145/3383313.3412488

Securities and Exchange Commission. (2019). *Regulation Best Interest: The broker-dealer standard of conduct* (Release No. 34-86031). https://www.sec.gov/rules/final/2019/34-86031.pdf

## Appendix: Team Reflections (Individual Contributions and Lessons)

The advanced technique (fixing cold start), the per-fund blend to test and the division of work were agreed in the team chat in December.

**Bijay Kumar Chhetri** built the advanced model and ran the final evaluation. He implemented Config F: implicit ALS, ridge and kNN attribute-to-factor mappings, the per-fund blend, and the rule that excludes cold funds with missing features, with eight unit tests. He wrote the constrained validation-only tuning for F, re-checked item-CF on a wider grid, extended the paired bootstrap to cold-fund recall and integrated the tuned CBF as Config Dt. He also ran the final test run, ablations, segment analysis and five-split robustness check, built the Phase 2 Colab notebook, wrote the automated number check and assembled the report. *Lesson:* an aggregate gain can hide a segment where the model fails. F's cold-start fix looked complete until the risk segments showed it almost absent for aggressive investors.

**Guanglei Han** tuned the content-based baseline so that it is not a strawman. He searched 162 combinations of feature-block weights, profile aggregation and similarity on validation, locked the best setting, tested it with a paired bootstrap and checked it over five validation resplits. He wrote the tuned engine that became Config Dt, and his integration notes flagged that Config F's tuning constraint had to be rechecked against the new baseline. *Lesson:* how well a baseline is tuned changes the conclusion. A 14% better CBF turned F's small cold-recall lead over it into a small deficit, neither statistically significant.

**Khushi Asopa** set the Phase 2 scope and wrote the summary and fallback design. She mapped the brief and rubric to a task list and saw that a user-side blending weight could not move cold-fund recall, which led to testing the blend per fund. She specified that cold funds with unmappable features are excluded rather than given a placeholder, asked for the cold-recall bootstrap against CBF and for coverage to be reported, designed the staged fallback chain, and drafted the executive summary and the limitations analysis. Her midterm popularity baseline is Config A. *Lesson:* check that a fix acts on the quantity that is actually broken before building it.

**Jiahe Cao** proposed the cold-start direction the team adopted: a switching hybrid whose content and collaborative weights depend on interaction counts, α = min(n/K, 1), from Module 11. Tested per fund, it is the blend in the ablations. Jiahe's midterm evaluation framework (ranking metrics, cold-fund recall, coverage, the batched runner) produces every number in this report. *Lesson:* test the simplest course technique first. Its null result showed exactly why a model-level change was needed.
