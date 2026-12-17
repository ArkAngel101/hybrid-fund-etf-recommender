# A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App

AAI 6650 Recommender Systems — Midterm Group Project — Group A
Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao

---

## Problem Framing

Retail investors face a large catalog of mutual funds and ETFs while most users interact with only a small fraction of available products. The recommendation task therefore uses implicit feedback rather than explicit ratings and is evaluated as a top-N ranking problem instead of a rating-prediction problem (Hu et al., 2008; Herlocker et al., 2004). The design must also address long-tail popularity, sparse user histories, and cold-start funds. Content-based features can score new funds before sufficient collaborative evidence exists, while collaborative filtering can capture behavioral relationships that fund attributes alone miss (Burke, 2002). Because investment products differ in risk, the system also applies a suitability constraint so recommendations do not rely only on behavioral similarity. Finally, coverage and novelty are evaluated alongside ranking accuracy to detect popularity concentration and over-specialization. Because the project uses synthetic data with known latent structure, its findings demonstrate algorithm behavior under controlled conditions rather than real-market investment performance (Figure 1).

## System Design Justification

No single paradigm meets all five constraints (Burke, 2002), so the system is a switching-then-cascade hybrid. Collaborative filtering exploits co-holding structure but cannot score a fund without history, and 60 of our 600 funds are held out as exactly that. Content-based filtering scores any fund from its attributes but is bounded by their quality. Investors with fewer than three training interactions, and every cold fund, are therefore served by content-based scores. Everyone else receives the top 100 collaborative candidates, re-ranked by a blend of 0.7 collaborative and 0.3 content score.

The collaborative engine is item-based: it needs a 600 x 600 similarity matrix, where a user-user matrix for 10,000 investors would need about 800 MB (Sarwar et al., 2001). Interactions are weighted holding 1.0, purchase 0.7 and watchlist add 0.4, forming one confidence-weighted matrix (Hu et al., 2008). Adjusted cosine subtracts each investor's mean level before comparing funds, and inverse user frequency down-weights ubiquitous index funds as evidence. The textbook form averages only over funds an investor touched, which with six or seven holdings leaves little but strength differences, and it scored NDCG@10 of 0.047. Centring over the whole catalogue, so untouched funds count as zero, scored 0.136.

The suitability filter is a hard mask applied at the top-K step, not a penalty term. A soft penalty can be outvoted by a high enough score, which is wrong for a constraint that exists for regulatory reasons. At strict tolerance it leaves 52.6 percent of investor-fund pairs eligible. Neighbourhood size, shrinkage, the switching threshold and the blend weight were tuned on validation only, with the hybrid required to reach half of content-based cold-start recall.

## Evaluation Results

Everything was scored on one official split of `data_v1`: a per-user holdout using floor with at least one held-out interaction in validation and test, 60 cold funds stratified by risk and popularity, seed 42. Parameters were tuned on validation only and the test set was then scored once. Metrics use a fixed sample of 2,000 test users at k = 10. Because every configuration is scored on the same users, differences use a paired bootstrap (Figure 2, Table 1).

Personalisation beats popularity. Item-based collaborative filtering with IUF-weighted adjusted cosine (C) reaches Precision@10 of 0.0377 and NDCG@10 of 0.1357, against 0.0298 and 0.0985 for the popularity baseline (A) and 0.0035 and 0.0091 for random. The paired NDCG difference of C over A is +0.037 (95 percent interval 0.029 to 0.046), a 38 percent gain, and the interval excludes zero for plain cosine (B) and the hybrid (E) as well. B, C and E are not separable from one another.

Reach is where the configurations differ most. A earns its accuracy from 2.7 percent of the catalogue; C reaches 44 percent, E 60 percent and B 70 percent. Cold-start recall is exactly zero for every collaborative configuration. Content-based filtering reaches 0.087, but the hybrid reaches only 0.008 unfiltered and 0.032 with the suitability filter, close to random (0.028). The validation sweep shows the price of more: raising the content weight from 0.3 to 0.5 lifts cold-start recall from 0.045 to 0.082 while NDCG falls by 4 percent.

## Limitation Analysis

Four failure modes show in the results. Popularity bias: the baseline earns an NDCG@10 of 0.0985 from 2.7 percent of the catalogue, so accuracy alone flatters it; novelty (3.1 bits against 4.1 for C) and coverage expose it. Sparsity: the gain of collaborative filtering over the baseline grows with activity, from +0.001 in Precision@10 for investors with two to six training interactions to +0.013 for those with eight to eleven, so thin histories are weakest. Cold start is structural: the zero for every collaborative configuration is exact, and the hybrid's recall stays near random. Over-specialisation shows in intra-list diversity, 0.079 for content-based filtering against 0.592 for the baseline: its lists span 96.5 percent of the catalogue, yet each list is nearly homogeneous.

The switching threshold exposes a tension we did not resolve. Raising it from 3 to 9 cuts validation Precision@10 from 0.035 to 0.021 while cold-start recall climbs from 0.045 to 0.087, so the best setting depends on what the business values (Figure 3).

Two limits remain. The data is synthetic, so absolute values describe our generator and only the ordering should travel. And every number comes from one split and one seed: the paired intervals measure sampling noise over users, not variation across splits. The cold-start floor was fixed before the test results were seen and was not moved afterwards.

## Individual Contributions

Shared decisions (seed 42, floor holdout, stratified cold-fund selection, popularity as a count of holders) were agreed in the team chat on 21 October.

**Bijay Kumar Chhetri** built the shared dataset and the recommendation engines. He wrote the synthetic data generator (seed 42, five risk clusters, 22 index funds, noisy fund attributes) with its twelve checks, and obtained the instructor's approval to use it. He implemented item-based collaborative filtering (plain and adjusted cosine, shrinkage, IUF weights), the content-based engine, the switching-then-cascade hybrid, the hard suitability filter and validation-only tuning, with 22 unit tests. He found that textbook centring fell below popularity and replaced it, added the paired bootstrap, ran the tuned evaluation, and assembled the Colab notebook, the slide deck and this report. He presents slides 4 to 6.

**Guanglei Han** owned the experimental setup and the problem framing. He implemented the official split: 60 cold-start funds chosen stratified by fund risk and popularity tercile, a per-user floor holdout that keeps at least one item in both validation and test, and nine validity checks that every other module depends on, with tests. He shared a temporary split early so teammates could start, and raised the floor-versus-round and cold-fund selection questions with the team. He also produced the data sanity plots, the mapping of the project to course Modules 1 to 6, the references and the Problem Framing section, and presents slides 1 to 3.

**Khushi Asopa** built the feature matrix and the popularity baseline. Her matrix gives each fund 35 dimensions: one-hot vehicle, asset class, category and region, an ordinal risk level, a log-scaled expense ratio and an index-fund flag, with block weights so the 21 category columns cannot dominate and unit-length rows so a dot product is a cosine; it has seven tests. She implemented Config A, the popularity baseline, with seven tests, and raised the question of counting holders against summing the weighted signal, which the team settled in favour of the count. She owns the failure-mode analysis and the Limitation Analysis section, where the audit module and first draft prepared in the repository are hers to refine, and presents slides 7, 10 and 11.

**Jiahe Cao** built the evaluation framework. He implemented Precision, Recall and NDCG at 10, catalogue coverage, novelty, cold-fund recall and intra-list diversity, a ranking function that masks held funds with minus infinity and pads empty slots, the batched runner that scores every configuration on the same 2,000 users, the activity breakdown, validation-only sweeps and the plots, with 31 tests. He found and fixed a bug that misaligned the suitability mask with the sampled users, wrote the official run script and the first full report draft, and prepared the starting point for the failure audit. He raised the question of whether the course dataset was mandatory, and presents slides 8, 9 and 12.

---

## References

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*(4), 331–370. https://doi.org/10.1023/A:1021240730564

Cremonesi, P., Koren, Y., & Turrin, R. (2010). Performance of recommender algorithms on top-N recommendation tasks. In *Proceedings of the 4th ACM Conference on Recommender Systems* (pp. 39–46). ACM. https://doi.org/10.1145/1864708.1864721

Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). Evaluating collaborative filtering recommender systems. *ACM Transactions on Information Systems, 22*(1), 5–53. https://doi.org/10.1145/963770.963772

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. In *Proceedings of the 10th International Conference on World Wide Web* (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071
