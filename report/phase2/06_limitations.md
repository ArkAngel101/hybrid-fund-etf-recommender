## Limitations

**Cold start is matched, not solved.** Config F brings cold-fund recall up to the level of a tuned content-based model, but not beyond it: the F minus CBF interval includes zero. The mapping can only be as good as the fund attributes. Two funds with the same asset class, category, region, risk level and cost look identical to it, even when investors treat them differently.

**Accuracy was bought with reach.** Coverage fell from 0.682 to 0.438. The 0.40 floor in tuning limits the drop; it does not remove it. A less concentrated setting existed (α = 80: coverage 0.69, validation NDCG 0.130), so this was a choice, not a necessity.

**Synthetic data and one split.** All results come from one synthetic dataset. Attribute signal and investor behaviour are as strong as our generator made them, and real fund data are noisier, so the mapping may help less on them. Guanglei's five-resplit check shows CBF validation NDCG varying by about 0.005 (one standard deviation). Smaller differences should not be read as real; every gain we claim for F is larger.

**Tuning order.** The tuned CBF was added after the test set had been read for the other baselines. Its parameters were chosen on validation alone, but the comparison is not fully pre-registered. It does not change F, whose tuning was rechecked against the new CBF and chose the same setting.

**Offline metrics only.** Ranking metrics measure whether we predict what investors did, not whether the recommendations served them well. Suitability is a coarse five-level match that ignores horizon, liquidity and existing exposure. Measuring real benefit would need online experiments, which we do not have.
