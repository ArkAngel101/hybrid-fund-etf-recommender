# A Hybrid Mutual Fund and ETF Recommender, Phase 2: Fixing Cold Start

AAI 6650 Recommender Systems, Final Capstone, Group A
Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao

## Executive Summary

We built a mutual fund and ETF recommender for a retail brokerage app, evaluated on synthetic data (600 funds, 2,000 test investors). Phase 2 targeted the biggest weakness of our Phase 1 system: cold-start funds with no interaction history. The Phase 1 hybrid gave these funds a placeholder score, which left cold recall at 0.032, barely above a random list (0.028).

Our advanced model (Config F) trains matrix factorisation on warm funds and learns a mapping from fund attributes to the learned fund factors (Gantner et al., 2010). This gives cold funds a real collaborative score instead of a placeholder. Warm and cold funds are then ranked on the same scale.

On the test set, with the suitability filter on, Config F reached an NDCG@10 of 0.138. The Phase 1 hybrid scored 0.127 and a re-tuned content-based baseline 0.056. Cold recall rose from 0.032 to 0.094. Config F matches the tuned content-based model on cold funds rather than beating it: the difference is −0.003, and its bootstrap interval includes zero. A per-fund blending weight added no measurable gain; the improvement comes from the attribute mapping. The gains have a cost: catalogue coverage fell from 0.682 to 0.438.

In deployment, scoring takes about 0.02 ms per investor at p95, well within our 100 ms end-to-end target. The system falls back in stages, to the Phase 1 hybrid, then a single engine and finally a popularity list. The suitability filter is applied at every stage and never degrades. Our ethics assessment covers two risks: unsuitable recommendations (mis-selling), and concentration of exposure on popular funds, which the coverage drop makes more pressing.

## System Design

Phase 1 combined item-based collaborative filtering (CF) and content-based filtering (CBF) in a switching-then-cascade hybrid (Burke, 2002), with a hard suitability filter. Its weak point was structural: CF cannot score a fund nobody has held, so the hybrid gave each of the 60 cold funds the *average* CF score of the candidate list as a placeholder. A placeholder near the middle of the distribution almost never beats the best warm funds, so cold funds rarely reached a top-10 list.

Phase 2 replaces the placeholder with a real collaborative score (Config F). It has three steps.

1. **Implicit matrix factorisation.** Alternating least squares on the confidence-weighted interaction matrix (Hu et al., 2008) learns a 64-dimensional vector for every investor and every warm fund. Interaction strengths keep their Phase 1 values and enter as confidence 1 + α·strength.
2. **Attribute-to-factor mapping.** A ridge regression, fitted on the 540 warm funds, predicts a fund's factor vector from its attributes: asset class, category, region, vehicle, risk level, expense ratio and index status (Gantner et al., 2010). Applied to a cold fund, it gives that fund a vector in the same space as the warm funds.
3. **One scoring rule.** Every fund, warm or cold, is scored as investor vector · fund vector. Cold funds therefore compete with warm funds on one scale instead of being ranked below them by construction. A cold fund whose attributes are missing or all zero cannot be mapped. It is excluded from the candidate pool rather than given a placeholder.

We also tested the per-fund blend the team first proposed, α_i = min(n_i/K, 1), which mixes a fund's learned and mapped vectors by its history. It changed almost nothing. Cold funds get α_i = 0 under any K, so they are scored as before, and blending warm funds' vectors with their mapped vectors barely moves the ranking (test NDCG@10 0.1379 against 0.1380). The deployed model uses K = 0. The gain comes from the mapping.

The suitability filter is unchanged. It is a hard mask at the top-K step, so no score can outvote it. Factors, regularisation, confidence weight and mapping penalty were tuned on validation only. The rule was fixed before the grid ran: maximise NDCG@10, subject to cold-fund recall at least that of the stronger content-based baseline and catalogue coverage of at least 0.40. Ten of the 72 settings met both constraints. The rule chose 64 factors, α = 40 and regularisation 200.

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

## Deployment Specification

**Serving architecture.** Training runs offline as a nightly batch job. It fits the factorisation and the attribute mapping, then writes three artefacts to an in-memory store: investor vectors (64 floats each), a 600 × 64 fund matrix in which cold funds carry mapped vectors, and each investor's suitability mask. Per request, the service looks up the investor's vector and risk level, scores all 600 funds with one matrix-vector product, removes funds already held, applies the suitability mask and returns the top 10 with a short attribute-based explanation. A new fund needs no retraining: once its attributes are on file, the mapping gives it a vector at its next refresh.

**Latency budget.** The target is p95 below 100 ms end to end. Of that, 5 ms is for scoring, 15 ms for feature lookup and the rest for gateway, rendering and network. Measured in the notebook, scoring, masking and top-10 take 0.021 ms at p95 per investor (item-CF: 0.035 ms). Full retraining of 10,000 investors by 600 funds takes 11.5 s on a laptop CPU, so a nightly retrain is cheap.

**Fallbacks.** If scoring errors or has not returned by 80 ms, the service degrades in stages. First it serves the Phase 1 hybrid; if that is unavailable, a single engine (item-CF for investors with history, tuned CBF for thin profiles); and finally a popularity list. Investors with no history at all go straight to the popularity list. The suitability mask is applied at every stage and never degrades: if the risk profile cannot be read, nothing is recommended.

**Monitoring and retraining.**

| Metric | Threshold and action |
|---|---|
| Suitability violations in served lists | Any non-zero count: page on-call and switch to the popularity fallback |
| Replay NDCG@10 on the previous week's interactions | More than 10% below the validation value (0.139): retrain and re-tune |
| Catalogue coverage (weekly) | Below 0.40, the tuning floor: investigate popularity concentration |
| Share of impressions on the top 20 funds | Above 40%: enable diversity re-ranking (see Ethics) |
| Cold-fund impression share | Below half the cold funds' share of the eligible catalogue: check the mapping |
| p95 latency, error rate, fallback rate | p95 above 100 ms or fallback above 1% of requests: alert |
| New funds since the last re-tune | More than 10% of the catalogue: refit the mapping and re-tune |

Factors are refreshed nightly. A full re-tune runs quarterly, or sooner when a threshold above is crossed.

## Ethical Risk Assessment

**Risk 1: unsuitable recommendations (mis-selling).** *Mechanism.* CF learns from what similar investors hold, not from what a given investor can afford to lose. A volatile sector ETF that is popular with aggressive investors can score highly for a cautious investor who shares a few holdings with them. Config F adds a second path: the mapping gives new funds full-strength scores before anyone has held them, so an untested product can reach a top-10 list on its first day. *Stakeholders.* Retail investors, especially low-tolerance novices and retirees; the brokerage, which carries the liability; and regulators. *Mitigation.* The suitability filter is a hard mask that no score can outvote, and every reported result has it on. Risk questionnaires are refreshed yearly and after a life event, and a stale profile triggers the "recommend nothing" fallback. Complex products (leveraged or inverse funds) are excluded unless a human has reviewed them. Every list is logged for audit and carries an explanation and a "not personal advice" disclosure. *Regulation.* In the United States, FINRA Rule 2111 (suitability) and the SEC's Regulation Best Interest (care obligation) apply. In the European Union, the MiFID II suitability and appropriateness rules (Directive 2014/65/EU, Article 25) apply.

**Risk 2: concentration and conflicts of interest.** *Mechanism.* Recommending what is already popular makes it more popular. Config F reaches 0.438 of the catalogue against 0.682 for the Phase 1 hybrid, so investment flows concentrate on fewer funds. That undermines the diversification investors need (Markowitz, 1952) and starves smaller funds of exposure. If the platform earns revenue sharing on some funds, a model tuned on engagement can learn to favour them without anyone intending it. *Stakeholders.* Investors (less diversified portfolios), smaller fund issuers (less exposure) and the brokerage (conflict-of-interest duties). *Mitigation.* Tuning keeps coverage at or above 0.40, and monitoring tracks coverage and the impression share of the top 20 funds, with diversity re-ranking (a cap on funds per category) when the 40% threshold is crossed. Revenue and fee data are never model features, and any remaining conflicts are disclosed. *Regulation.* Regulation Best Interest's conflict-of-interest obligation applies, as does FINRA Rule 2210 on fair and balanced communications. The SEC's 2023 proposal on predictive data analytics, since withdrawn, showed that regulators are watching this area.

## Limitations

**Cold start is matched, not solved.** Config F brings cold-fund recall up to the level of a tuned content-based model, but not beyond it: the F minus CBF interval includes zero. The mapping can only be as good as the fund attributes. Two funds with the same asset class, category, region, risk level and cost look identical to it, even when investors treat them differently.

**Accuracy was bought with reach.** Coverage fell from 0.682 to 0.438. The 0.40 floor in tuning limits the drop; it does not remove it. A less concentrated setting existed (α = 80: coverage 0.69, validation NDCG 0.130), so this was a choice, not a necessity.

**Synthetic data.** All results come from one synthetic dataset, where attribute signal is as strong as our generator made it. Real fund data are noisier, so the mapping may help less. Cold recall rests on only 60 funds, and across resplits it moves by up to 0.07 for F.

**Tuning order.** The tuned CBF was added after the test set had been read for the other baselines. Its parameters were chosen on validation alone, but the comparison is not fully pre-registered. It does not change F, whose tuning was rechecked against the new CBF and chose the same setting.

**Offline metrics only.** Ranking metrics measure whether we predict what investors did, not whether the recommendations served them well. Suitability is a coarse five-level match that ignores horizon, liquidity and existing exposure. Measuring real benefit would need online experiments, which we do not have.

## References

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*(4), 331–370. https://doi.org/10.1023/A:1021240730564

European Parliament & Council of the European Union. (2014). Directive 2014/65/EU on markets in financial instruments (MiFID II). *Official Journal of the European Union, L 173*, 349–496.

Financial Industry Regulatory Authority. (n.d.-a). *FINRA Rule 2111: Suitability*. https://www.finra.org/rules-guidance/rulebooks/finra-rules/2111

Financial Industry Regulatory Authority. (n.d.-b). *FINRA Rule 2210: Communications with the public*. https://www.finra.org/rules-guidance/rulebooks/finra-rules/2210

Gantner, Z., Drumond, L., Freudenthaler, C., Rendle, S., & Schmidt-Thieme, L. (2010). Learning attribute-to-feature mappings for cold-start recommendations. In *2010 IEEE International Conference on Data Mining* (pp. 176–185). IEEE. https://doi.org/10.1109/ICDM.2010.129

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91. https://doi.org/10.2307/2975974

Securities and Exchange Commission. (2019). *Regulation Best Interest: The broker-dealer standard of conduct* (Release No. 34-86031). https://www.sec.gov/rules/final/2019/34-86031.pdf

Securities and Exchange Commission. (2023). *Conflicts of interest associated with the use of predictive data analytics by broker-dealers and investment advisers* (Release No. 34-97990; proposed rule, withdrawn 2025).

## Individual Contributions (Phase 2)

The advanced technique (fix cold start), the per-fund blend to test and the division of work were agreed in the team chat in December.

**Bijay Kumar Chhetri** built the advanced model and ran the final evaluation. He implemented Config F: implicit ALS, a ridge and a kNN attribute-to-factor mapping, the per-fund blend, and the rule that excludes cold funds with missing features, with eight unit tests. He wrote the constrained validation-only tuning for F, re-checked item-CF on a wider grid, extended the paired bootstrap to cold-fund recall, and integrated the tuned CBF as Config Dt. He ran the final test run, the ablations and the five-split robustness check, built the Phase 2 Colab notebook, and wrote the system design, serving and latency, and mis-selling sections, the automated number check and the assembled report.

**Guanglei Han** tuned the content-based baseline so that it is not a strawman. He searched 162 combinations of feature-block weights, profile aggregation and similarity on validation, locked the best setting, tested it on the test split with a paired bootstrap, and checked it over five validation resplits. He wrote the tuned engine that became Config Dt, and his integration notes flagged that Config F's tuning constraint had to be rechecked against the new baseline.

**Khushi Asopa** set the Phase 2 scope and wrote the summary and fallback design. She mapped the brief and rubric to a task list and identified that a user-side blending weight could not move cold-fund recall, which led to the per-fund blend. She specified the rule that cold funds with unmappable features are excluded rather than given a placeholder, asked for the cold-recall bootstrap against CBF and for coverage to be reported, designed the staged fallback chain, and drafted the executive summary and the limitations analysis. Her midterm popularity baseline is Config A.

**Jiahe Cao** proposed the cold-start direction the team adopted: a switching hybrid whose content and collaborative weights depend on interaction counts, α = min(n/K, 1), from Module 11. Tested per fund, it is the blend in the ablations. Jiahe's midterm evaluation framework (ranking metrics, cold-fund recall, coverage, the batched runner) produces every number in this report.
