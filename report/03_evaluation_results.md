# Evaluation Results

**Author:** Jiahe · **Budget:** ~250 words

<!-- Numbers from results/tables/configs_unfiltered.csv, data_v1 seed 42,
     2,000-user sample, k=10. Reproduce with scripts/run_experiments.py. -->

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
