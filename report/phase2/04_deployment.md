## Deployment Specification

**Serving architecture.** Training runs offline as a nightly batch job. It fits the factorisation and the attribute mapping, then writes three artefacts to an in-memory store: investor vectors (64 floats each), a 600 × 64 fund matrix in which cold funds carry mapped vectors, and each investor's suitability mask. Per request, the service looks up the investor's vector and risk level, scores all 600 funds with one matrix-vector product, removes funds already held, applies the suitability mask and returns the top 10 with a short attribute-based explanation. A new fund needs no retraining: once its attributes are on file, the mapping gives it a vector at its next refresh, which is the cold-start problem Phase 2 set out to solve.

**Latency budget.** The target is p95 below 100 ms end to end. Of that, 5 ms goes to scoring, 15 ms to feature lookup and the rest to the gateway, explanation rendering and the network. Measured in the notebook, scoring, masking and top-10 take 0.022 ms at p95 per investor (item-CF: 0.040 ms). Full retraining of 10,000 investors by 600 funds takes 12.5 s on a laptop CPU, so a nightly retrain is cheap.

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
