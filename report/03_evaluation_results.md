# Evaluation Results

**Author:** Jiahe · **Budget:** ~250 words

<!-- Cover: configs A-E, metrics, sample size (~2,000 test users) and seed, headline results, sensitivity sweeps. Cite Cremonesi et al. (2010), Herlocker et al. (2004). -->

<!-- PROVENANCE, 19 Oct. Draft below is written against the MovieLens 100K prototype in
     notebooks/evaluation_prototype_ml100k.executed.ipynb, NOT against the fund dataset in
     docs/data_contract.md. Every figure quoted is a MovieLens figure. The open question is
     in docs/dataset_decision.md. If the project stays on funds, this section is rewritten
     from the fund run; the structure holds either way, the numbers do not. 218 words. -->

All configurations were scored on MovieLens 100K using the dataset's own ua split, which holds out exactly ten ratings per user, with a relevance threshold of four and k of ten. Six metrics were reported: Precision@10, Recall@10, NDCG@10, catalog coverage, novelty and cold-item recall, with intra-list diversity alongside them. Two references frame the numbers: random selection at 0.0029 and a popularity baseline at 0.0735.

Item-based collaborative filtering with plain cosine performed best at 0.1527, twice the popularity baseline. Adding inverse user frequency and mean-centering cut precision to 0.0783 while catalog coverage rose from 0.29 to 0.57 and novelty from 2.26 to 4.55. That is the down-weighting working as intended rather than a regression: the popular head stops dominating similarity, and the system pays for breadth in accuracy. Content-based filtering alone reached 0.0102, and its intra-list diversity of 0.099 shows why. Nineteen binary genre flags cannot separate films within a genre, so the lists are near-homogeneous. The hybrid landed at 0.0690 with the widest catalog coverage of any configuration at 0.60.

The dominant failure mode on the accuracy side is popularity bias: the baseline reaches 0.0735 while touching five percent of the catalogue. Cold-item recall could not be measured, because the ua split leaves only two films without training ratings and one user with a cold film held out.
