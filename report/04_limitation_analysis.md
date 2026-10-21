# Limitation Analysis

**Author:** Khushi · **Budget:** ~200 words

Four failure modes show in the results. Popularity bias: the baseline earns an NDCG@10 of 0.0985 from 2.7 percent of the catalogue, so accuracy alone flatters it; novelty (3.1 bits against 4.1 for C) and coverage expose it. Sparsity: the gain of collaborative filtering over the baseline grows with activity, from +0.001 in Precision@10 for investors with two to six training interactions to +0.013 for those with eight to eleven, so thin histories are where it is weakest. Cold start is structural: the zero for every collaborative configuration is exact, and the hybrid's recall stays near random. Over-specialisation shows in intra-list diversity, 0.079 for content-based filtering against 0.592 for the baseline: its lists span 96.5 percent of the catalogue, yet each list is nearly homogeneous.

The switching threshold exposes a tension we did not resolve. Raising it from 3 to 9 cuts validation Precision@10 from 0.035 to 0.021 while cold-start recall climbs from 0.045 to 0.087, so the best setting depends on what the business values.

Two limits are ours. The data is synthetic, so absolute values describe our generator and only the ordering should travel. And every number comes from one split and one seed: the paired intervals measure sampling noise over users, not variation across splits. The cold-start floor was fixed before the test results were seen and was not moved afterwards.
