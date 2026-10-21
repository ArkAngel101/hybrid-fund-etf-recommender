# A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App

AAI 6650 Recommender Systems — Midterm Group Project — Group A
Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao

---

## Problem Framing

Retail investors face a large catalog of mutual funds and ETFs while most users interact with only a small fraction of available products. The recommendation task therefore uses implicit feedback rather than explicit ratings and is evaluated as a top-N ranking problem instead of a rating-prediction problem (Hu et al., 2008; Herlocker et al., 2004). The design must also address long-tail popularity, sparse user histories, and cold-start funds. Content-based features can score new funds before sufficient collaborative evidence exists, while collaborative filtering can capture behavioral relationships that fund attributes alone miss (Burke, 2002). Because investment products differ in risk, the system also applies a suitability constraint so recommendations do not rely only on behavioral similarity. Finally, coverage and novelty are evaluated alongside ranking accuracy to detect popularity concentration and over-specialization. Because the project uses synthetic data with known latent structure, its findings demonstrate algorithm behavior under controlled conditions rather than real-market investment performance.

## System Design Justification

Neither family suffices alone. Collaborative filtering exploits the co-holding structure that
carries most of the signal, but it cannot score a fund with no interaction history, and 60 of
our 600 funds are exactly that. Content-based filtering can score any fund from its attributes
but is bounded by how well those attributes separate funds, and it tends to recommend more of
what an investor already holds. We therefore use a switching-then-cascade hybrid: investors
with fewer than `min_interactions` training interactions, and all cold funds, are served by
content-based scores, and everyone else gets collaborative candidates re-ranked by content
similarity.

Within collaborative filtering we compare plain cosine against IUF-weighted adjusted cosine.
Adjusted cosine centres each fund's vector before computing similarity, which removes the
tendency of universally held funds to look similar to everything; inverse user frequency
down-weights those same funds as neighbours. Both are attempts at the popularity bias that
the baseline exposes.

The suitability filter is a hard mask, not a penalty term, and it is applied at the top-K step
rather than inside any engine. A soft penalty can always be outvoted by a high enough score,
which is the wrong behaviour for a constraint that exists for regulatory reasons. At tolerance
0 the rule `fund_risk <= risk_level` leaves 52.6 percent of investor-fund pairs eligible.

## Evaluation Results

All configurations were scored on one split of `data_v1`: a per-user holdout using floor with
at least one held-out interaction in each of validation and test, 60 cold funds stratified by
risk level and popularity tercile, seed 42 throughout. Metrics come from a fixed sample of
2,000 test investors at k equals 10. Tuning used validation only; the test set was read once.

Config C, item-based collaborative filtering with IUF-weighted adjusted cosine, reached the
highest Precision@10 at 0.0372, against 0.0299 for the popularity baseline and 0.0035 for
random, and the same ordering holds on Recall@10 and NDCG@10. That result has to be read
carefully. The 2SE band on these precision figures is roughly 0.0085 and C's lead over the
baseline is 0.0073, so A, B, C and E are not separable on accuracy, and the honest statement
is that personalisation did not beat popularity by a margin this sample can resolve.

What does separate them is reach. The baseline earns its accuracy while touching 2.7 percent
of the catalogue; the hybrid reaches 87.7 percent at the same accuracy, a thirty-threefold
difference in how much of the product range is ever recommended. Cold-start recall divides
them more sharply still: every collaborative configuration scores exactly zero, because a fund
with no training interactions has no neighbours to be reached through, while content-based
filtering reaches 0.0873 and the hybrid 0.0445. Switching the suitability filter on lifts the
hybrid to 0.0618, since masking unsuitable popular funds leaves room for suitable unknown ones.

Stratifying by activity exposes the sparsity mechanism. The baseline rises only 0.0194 to
0.0397 across activity levels while collaborative accuracy climbs 0.0209 to 0.0523, so the
gradient belongs to the collaborative signal rather than to the investors.

## Limitation Analysis

Four failure modes are visible in the table. Popularity bias is the clearest: configuration A
earns competitive accuracy from 2.7 percent of the catalogue, which is what makes accuracy
alone an inadequate report. Sparsity appears in the activity breakdown, where collaborative
accuracy depends on interaction count and the baseline does not. Cold start is structural, not
tunable — the zero is exact for every collaborative configuration. Over-specialisation shows in
intra-list diversity, where content-based filtering returns 0.079 against 0.592 for the
baseline, meaning its ten suggestions are near-duplicates of each other.

The sweep on the hybrid's switching threshold exposes a tension we did not resolve. Precision
falls from 0.0334 to 0.0209 as the threshold rises from 3 to 9, while cold-start recall climbs
from 0.0756 to 0.0914, so the content-based path buys coverage at a real accuracy cost and the best
setting depends on which the business wants.

Two limits are ours rather than the methods'. The data is synthetic, so absolute values
describe our generator and only the relative ordering should travel. And every number comes
from a single split at one seed; the 2SE bands are reported for that reason, and differences
smaller than roughly 0.0085 in precision should be treated as unresolved rather than real.

## References

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and
User-Adapted Interaction, 12*(4), 331–370.

Cremonesi, P., Koren, Y., & Turrin, R. (2010). Performance of recommender algorithms on top-N
recommendation tasks. In *Proceedings of the Fourth ACM Conference on Recommender Systems*
(pp. 39–46).

Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). Evaluating
collaborative filtering recommender systems. *ACM Transactions on Information Systems, 22*(1),
5–53.

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering
recommendation algorithms. In *Proceedings of the 10th International Conference on World Wide
Web* (pp. 285–295).
