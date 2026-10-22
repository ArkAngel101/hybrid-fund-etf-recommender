# Evaluation Results

**Author:** Jiahe · **Budget:** ~250 words

<!-- Numbers from results/tables/configs_unfiltered.csv and configs_suitability.csv, data_v1
     seed 42, 2,000-user sample, k=10. Reproduce with scripts/run_experiments.py or
     notebooks/AAI6650_Midterm_GroupA.ipynb. -->

All configurations were scored on one split of `data_v1`: a per-user holdout using floor with
at least one held-out interaction in each of validation and test, 60 cold funds stratified by
risk level and popularity tercile, seed 42 throughout. Metrics come from a fixed sample of
2,000 test investors at k equals 10. Tuning used validation only; the test set was read once.

Config C, item-based collaborative filtering with IUF-weighted adjusted cosine, reached the
highest Precision@10 at 0.0372, against 0.0299 for the popularity baseline and 0.0035 for
random, and the same ordering holds on Recall@10 and NDCG@10. That result has to be read
carefully. The 2SE band on these precision figures is roughly 0.0085 and C's lead over the
baseline is 0.0073, so A, B, C and E are not separable on accuracy, and the honest statement
is that personalisation did not beat popularity by a margin this sample can resolve.

What does separate them is reach. The baseline earns its accuracy while touching 2.7 percent
of the catalogue; the hybrid reaches 87.7 percent at the same accuracy, a thirty-threefold
difference in how much of the product range is ever recommended. Cold-start recall divides
them more sharply still: every collaborative configuration scores exactly zero, because a fund
with no training interactions has no neighbours to be reached through, while content-based
filtering reaches 0.0873 and the hybrid 0.0445. Switching the suitability filter on lifts the
hybrid to 0.0618, since masking unsuitable popular funds leaves room for suitable unknown ones.

Stratifying by activity exposes the sparsity mechanism. The baseline rises only 0.0194 to
0.0397 across activity levels while collaborative accuracy climbs 0.0209 to 0.0523, so the
gradient belongs to the collaborative signal rather than to the investors.
