## Limitations and Next Step

**Most significant: cold start is improved, but not beyond tuned CBF, and unevenly.** Overall, F's cold recall shows no statistically significant difference from tuned CBF's. For aggressive investors it falls to 0.008. A plausible reason is that their wider eligible set lets strong warm funds crowd cold funds out.

**Accuracy was bought with reach.** Coverage fell from 0.682 to 0.438. A less concentrated setting existed (α = 80: coverage 0.69, validation NDCG 0.130), so this was a choice, not a necessity.

**Evidence base.** The data are synthetic, so attribute signal is as strong as our generator made it. Cold recall rests on 60 funds and moves by up to 0.07 for F across resplits. The tuned CBF was added after the test set had been read for the other baselines, though its parameters were chosen on validation alone. All metrics are offline. Suitability is a coarse five-level match that ignores horizon and existing exposure.

**Next step.** We would build a graph-based recommender, LightGCN (He et al., 2020), over an investor–fund–attribute graph. Cold funds connect to warm ones through shared attribute nodes, so they receive collaborative signal through message passing rather than through one linear map. Cold recall within each risk segment would be the acceptance test.
