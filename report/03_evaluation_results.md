# Evaluation Results

**Author:** Jiahe · **Budget:** ~250 words

Everything was scored on one official split of `data_v1`: a per-user holdout using floor with at least one held-out interaction in validation and test, 60 cold funds stratified by risk and popularity, seed 42. Parameters were tuned on validation only and the test set was then scored once. Metrics use a fixed sample of 2,000 test users at k = 10. Because every configuration is scored on the same users, differences are tested with a paired bootstrap rather than an unpaired band.

Personalisation beats popularity. Item-based collaborative filtering with IUF-weighted adjusted cosine (C) reaches Precision@10 of 0.0377 and NDCG@10 of 0.1357, against 0.0298 and 0.0985 for the popularity baseline (A) and 0.0035 and 0.0091 for random. The paired NDCG difference of C over A is +0.037 (95 percent interval 0.029 to 0.046), a 38 percent gain, and the interval excludes zero for plain cosine (B) and the hybrid (E) as well. B, C and E are not separable from one another. The textbook centring scores 0.047.

Reach is where the configurations differ most. A earns its accuracy from 2.7 percent of the catalogue; C reaches 44 percent, E 60 percent and B 70 percent. Cold-start recall is exactly zero for every collaborative configuration. Content-based filtering reaches 0.087, but the hybrid reaches only 0.008 unfiltered and 0.032 with the suitability filter, close to random (0.028). The validation sweep shows the price of more: raising the content weight from 0.3 to 0.5 lifts cold-start recall from 0.045 to 0.082 while NDCG falls by 4 percent.
