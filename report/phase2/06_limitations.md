## Limitations

**Cold start is matched, not solved.** Config F brings cold-fund recall up to the level of a tuned content-based model, but not beyond it: the F minus CBF interval includes zero. The mapping can only be as good as the fund attributes. Two funds with the same asset class, category, region, risk level and cost look identical to it, even when investors treat them differently.

**Accuracy was bought with reach.** Coverage fell from 0.682 to 0.438. The 0.40 floor in tuning limits the drop; it does not remove it. A less concentrated setting existed (α = 80: coverage 0.69, validation NDCG 0.130), so this was a choice, not a necessity.

**Synthetic data.** All results come from one synthetic dataset, where attribute signal is as strong as our generator made it. Real fund data are noisier, so the mapping may help less. Cold recall rests on only 60 funds, and across resplits it moves by up to 0.07 for F.

**Tuning order.** The tuned CBF was added after the test set had been read for the other baselines. Its parameters were chosen on validation alone, but the comparison is not fully pre-registered. It does not change F, whose tuning was rechecked against the new CBF and chose the same setting.

**Offline metrics only.** Ranking metrics measure whether we predict what investors did, not whether the recommendations served them well. Suitability is a coarse five-level match that ignores horizon, liquidity and existing exposure. Measuring real benefit would need online experiments, which we do not have.
