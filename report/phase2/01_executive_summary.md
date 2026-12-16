## Executive Summary

We built a hybrid mutual fund and ETF recommender for a retail brokerage app. It is evaluated on synthetic data covering 600 funds, with 2,000 investors in the test sample. Phase 2 targeted the biggest weakness of our Phase 1 system: cold-start funds with no interaction history. The Phase 1 hybrid gave these funds a placeholder score, which left cold recall at 0.032, barely above a random list (0.028).

Our advanced model (Config F) trains matrix factorisation on warm funds and learns a mapping from fund attributes to the learned fund factors (Gantner et al., 2010). This gives cold funds a real collaborative score instead of a placeholder. Warm and cold funds are then ranked on the same scale.

On the test set, with the suitability filter on, Config F reached an NDCG@10 of 0.138. The Phase 1 hybrid scored 0.127 and a re-tuned content-based baseline 0.056. Cold recall rose from 0.032 to 0.094. Config F matches the tuned content-based model on cold funds rather than beating it: the difference is −0.003, and its bootstrap interval includes zero. A per-fund blending weight added no measurable gain; the improvement comes from the attribute mapping. The gains have a cost: catalogue coverage fell from 0.682 to 0.438.

In deployment, scoring takes about 0.02 ms per investor at p95, well within our 100 ms end-to-end target. The system falls back in stages, to the Phase 1 hybrid, then a single engine and finally a popularity list. The suitability filter is applied at every stage and never degrades. Our ethics assessment covers two risks: unsuitable recommendations (mis-selling), and concentration of exposure on popular funds, which the coverage drop makes more pressing.
