# System Design Justification

**Author:** Bijay · **Budget:** ~300 words

<!-- Draft from the data_v1 run, 21 Oct. Owner please edit freely. -->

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
