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
