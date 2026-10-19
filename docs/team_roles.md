# Team Roles and Checklists

Slide allocation (12 slides, 3 per member, each member presents their own).

Report budget: 800–1,000 words total (~300 + ~150 + ~200 + ~250 = ~900).

---

## Bijay: Core recommendation engine (CF, CBF, hybrid)

**Code:** `src/engines/` · **Report:** System Design Justification (~300 words) · **Slides (3):** hybrid architecture, CF and CBF engines, hybrid logic and suitability filter

- [ ] CF engine: item-based, plain cosine (Config B) and IUF-weighted adjusted cosine (Config C), with shrinkage
- [ ] CF comparison variant: user-based, restricted to risk-profile neighbors, computed in chunks
- [ ] CBF engine: decayed, position-weighted user profile and cosine scoring, including cold-start funds (Config D)
- [ ] Switching-then-cascade hybrid: switch to CBF for cold users or funds; otherwise re-rank CF candidates by CBF score
- [ ] Hard suitability filter and top-K generation (Config E)
- [ ] Tune `k`, shrinkage and switching threshold on **validation only**
- [ ] Integration: assemble everyone's modules into one notebook (`notebooks/`)
- [ ] Review hybrid behavior in Phase 5
- [ ] Report section + 3 slides

**Inputs:** `R_train`, `R_val`, `cold_flags`, `F`, `risk_level`, `fund_attributes`
**Outputs:** score matrices `(10000, 600)` float32 for each config

---

## Guanglei: Experimental setup and problem framing

**Code:** `src/data_split/` · **Report:** Problem Framing (~150 words), theory mapping to Modules 1–6, APA references · **Slides (3):** title, problem and constraints, dataset and experimental setup

- [ ] Cold-start fund holdout (~60 funds with no train interactions) → `cold_flags`
- [ ] Per-user holdout split utility → `R_train`, `R_val`, `R_test`
- [ ] Data sanity plots: sparsity, popularity distribution, cluster structure → `results/figures/`
- [ ] Publish a quick temporary split early so others can start
- [ ] Theory mapping to Modules 1–6; maintain `docs/references.md` (APA)
- [ ] Report section + 3 slides

**Inputs:** `R`, `risk_level`, shared data file
**Outputs:** `R_train`, `R_val`, `R_test`, `cold_flags`, sanity plots

---

## Khushi: Feature matrix, baseline and failure-mode analysis

**Code:** `src/features/` · **Report:** Limitation Analysis (~200 words) · **Slides (3):** feature matrix and baseline, failure modes, limitations

- [ ] Fund feature matrix `F` (600 × d): encode asset class, category, region; scale expense ratio and risk level
- [ ] Popularity baseline (Config A)
- [ ] Failure-mode audit of results: popularity bias, sparsity, cold start, over-specialization
- [ ] Limitation notes, including synthetic-data caveats
- [ ] Report section + 3 slides

**Inputs:** `fund_attributes`, `R_train` (baseline)
**Outputs:** `F`, `scores_popularity`, failure-mode notes in `results/`

---

## Jiahe: Evaluation framework and experiments

**Code:** `src/evaluation/` · **Report:** Evaluation Results (~250 words) · **Slides (3):** evaluation setup, results, conclusion

- [ ] Metric functions: Precision@10, Recall@10, NDCG@10, catalog coverage, novelty, cold-fund recall. Test on toy data (`tests/`)
- [ ] Experiment runner for Configs A–E on identical splits, batched, fixed random sample of ~2,000 test users (report size and seed)
- [ ] Per-activity-level breakdown
- [ ] Sensitivity sweeps over `k` and switching threshold
- [ ] Result plots and tables → `results/figures/`, `results/tables/`
- [ ] Report section + 3 slides

**Inputs:** score matrices, `R_train`/`R_val`/`R_test`, `cold_flags`
**Outputs:** metric tables, figures

---

## Shared (everyone)

- [ ] Phase 1: agree on `data_contract.md` open items
- [ ] Phase 6: merge report, check total word count (≤ 1,000), rehearse, QA, submit
- [ ] Phase 6: merge slides into one 12-slide deck
