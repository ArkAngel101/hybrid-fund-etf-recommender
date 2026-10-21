# A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App

AAI 6650 Recommender Systems — Midterm Group Project — Group A
Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao

---

## Problem Framing

A retail brokerage wants to suggest mutual funds and ETFs to investors who already hold a
portfolio. The domain differs from the familiar ratings setting in three ways that change the
design rather than decorate it. Feedback is implicit: an investor never rates a fund, and we
observe only holdings, purchases and watchlist adds, which we weight 1.0, 0.7 and 0.4. The
catalogue is long-tailed, with 22 index funds carrying 26 percent of all interactions. And a
recommendation here is regulated advice, so a fund whose risk exceeds the investor's profile
must not be shown at all, however well it scores.

We evaluate on a shared synthetic dataset of 10,000 investors and 600 funds generated with
seed 42, with five latent risk clusters, noisy fund attributes and 60 cold-start funds. Because
we control the generator, the true cluster structure is known and held in a separate file used
only for checking, never as model input.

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

All configurations were scored on one split of `data_v1`, a per-user holdout using floor with
at least one held-out interaction in each of validation and test, 60 cold funds stratified by
risk and popularity tercile, seed 42 throughout. Metrics are computed on a fixed sample of
2,000 test users at k equals 10. Tuning used validation only; the test set was read once.

Config C, item-based collaborative filtering with IUF-weighted adjusted cosine, reached the
highest Precision@10 at 0.0294, against 0.0236 for the popularity baseline and 0.0035 for
random. The same ordering holds on Recall@10 and NDCG@10. It should be read carefully: the
2SE band on these precision figures is roughly 0.0075, so A, B, C and E are not separable on
accuracy alone, and the honest statement is that personalisation did not beat a popularity
baseline by a margin this sample can resolve.

What does separate them is reach. The baseline achieves its accuracy while touching 2.5
percent of the catalogue; C reaches 62.7 percent and the hybrid 91.8 percent at the same
accuracy. Cold-start recall is the sharper division still: every collaborative configuration
scores exactly zero, because a fund with no training interactions has no neighbours, while
content-based filtering reaches 0.0469 and the hybrid 0.0317. Adding the suitability filter
raises the hybrid's cold-start recall to 0.0527, since filtering out unsuitable popular funds
leaves room for suitable unknown ones.

Stratifying by activity shows the sparsity mechanism directly. The baseline is nearly flat
across activity levels, 0.0212 to 0.0254, while collaborative accuracy climbs from 0.0194 to
0.0363. Sweeps on validation confirm the trade is structural rather than a lucky parameter:
raising neighbourhood size from 20 to 100 lifts precision from 0.0274 to 0.0292 while coverage
falls from 0.768 to 0.640.

## Limitation Analysis

Four failure modes are visible in the table. Popularity bias is the clearest: configuration A
earns competitive accuracy from 2.5 percent of the catalogue, which is what makes accuracy
alone an inadequate report. Sparsity appears in the activity breakdown, where collaborative
accuracy depends on interaction count and the baseline does not. Cold start is structural, not
tunable — the zero is exact for every collaborative configuration. Over-specialisation shows in
intra-list diversity, where content-based filtering returns 0.0735 against 0.5699 for the
baseline, meaning its ten suggestions are near-duplicates of each other.

The sweep on the hybrid's switching threshold exposes a tension we did not resolve. Precision
falls from 0.0323 to 0.0203 as the threshold rises from 3 to 9, while cold-start recall stays
near 0.052, so the content-based path buys coverage at a real accuracy cost and the best
setting depends on which the business wants.

Two limits are ours rather than the methods'. The data is synthetic, so absolute values
describe our generator and only the relative ordering should travel. And every number comes
from a single split at one seed; the 2SE bands are reported for that reason, and differences
smaller than roughly 0.0075 in precision should be treated as unresolved rather than real.

---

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
