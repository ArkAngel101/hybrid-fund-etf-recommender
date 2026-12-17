# Statement of Individual Contribution

**Bijay Kumar Chhetri** · AAI 6650 Recommender Systems · Final Capstone (Phase 2) · Group A
Team: Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao

**System design.** I designed and implemented the advanced technique, Config F: implicit-feedback matrix factorisation (alternating least squares) with an attribute-to-factor mapping that gives cold funds a collaborative score (Gantner et al., 2010). I implemented the ridge and nearest-neighbour mappings, the per-fund blending weight the team proposed, and the rule that excludes cold funds with missing features, with unit tests. I wrote the validation-only tuning for F, with its pre-registered constraints on cold recall and coverage.

**Evaluation.** I re-checked the item-CF baseline on a wider grid, integrated Guanglei's tuned content-based baseline, extended the paired bootstrap to cold-fund recall, and ran the final test comparison of TopPop, item-CF, CBF, the Phase 1 hybrid and Config F. I also ran the ablations, the segment analysis by investor activity and risk profile, and the five-split robustness check. I built the Colab notebook so that its output matches the report exactly, and wrote a script that checks every number in the report against the results files.

**Deployment and ethics.** I wrote the serving architecture, the latency budget (from measured scoring and retraining times) and the 10× scale analysis, and contributed the mis-selling risk and the feasibility argument for our mitigations. I assembled and edited the full report.

**Most important lesson.** An aggregate gain can hide a segment where the model fails. Config F's cold-start fix looked complete overall, until the risk segments showed it was almost absent for aggressive investors. I now treat segment-level results and properly tuned baselines as part of the result itself, not as optional extras.
