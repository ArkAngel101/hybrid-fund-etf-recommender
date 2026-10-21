# engines: Bijay

CF engine, CBF engine, hybrid logic, suitability filter, tuning.

**Produces:** score matrices (n_users × n_funds, float32) for Configs B, C, D, E
**Consumes:** `R_train`, `R_val`, `cold_flags`, `F`, `risk_level`, `fund_attributes` (see `docs/data_contract.md`)

| File | What it does |
|---|---|
| `cf.py` | `item_similarity` (plain / adjusted cosine, shrinkage), `iuf_weights`, `item_cf_scores`, `user_cf_scores` (risk-restricted, chunked) |
| `cbf.py` | `user_profiles` (decayed, position-weighted; optional recency), `cbf_scores` (cosine, works for cold funds) |
| `hybrid.py` | `hybrid_scores`: switch to CBF for cold users/funds, else cascade CF candidates re-ranked by CBF (`cbf_weight` blend) |
| `suitability.py` | `top_k`: mask held funds, hard risk filter, batched top-K |
| `pipeline.py` | `build_scores(config, ...)` for B/C/D/E and `score_builder(config, param, ...)`, the callable `evaluation.breakdowns.sweep` expects |
| `tuning.py` | `tune`: k, shrinkage, `min_interactions`, `cbf_weight` on **validation only**, with a cold-start floor (see below); small NDCG/precision/recall/cold-recall helpers |

Configs: B = `item_similarity(adjusted=False)` + `item_cf_scores`; C = `item_similarity(adjusted=True, shrinkage)` + `item_cf_scores(fund_weights=iuf_weights(R_train))`; D = `cbf_scores(user_profiles(...), F)`; E = `hybrid_scores(...)` then `top_k(..., apply_suitability=True)`.

Design notes
- IUF weights are applied to the *evidence* funds when scoring: a per-column weight cancels in item-item cosine.
- Adjusted cosine centers each user over **all** funds (`center="all"`, default), so untouched funds count as zero and "held together" survives. The textbook version, centering over only the user's touched funds (`center="observed"`), collapses on implicit data with a few touched funds scored 1.0/0.7/0.4 (NDCG@10 about 0.05 vs 0.15 on data_v1, below popularity). It is kept as a comparison for the report.
- Suitability rule: a fund is allowed if `fund_risk <= user_risk + tolerance` (`tolerance=0` strict). The risk scale is still an open item in `docs/data_contract.md`.
- Tuning keeps the hybrid cold-start-capable: it maximizes NDCG@10 among settings whose cold-fund recall@10 is at least `cold_recall_floor` (default 0.5) × the CBF-only cold-fund recall, all on validation. If no setting reaches the floor it returns the highest cold recall and sets `floor_met=False`. `cold_recall_floor=None` turns this off.
- Hybrid `cbf_weight=1` is the pure "re-rank CF candidates by CBF" design; lower values keep CF signal when fund features are weak.

Run: `python tests/test_engines.py` (unit tests) and `python scripts/run_engines_v1.py` (A-E end to end on data_v1 with a TEMPORARY split and placeholder features, validation only; needs matplotlib for the evaluation package).
