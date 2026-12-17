# Hybrid Mutual Fund & ETF Recommender for a Retail Brokerage App

Midterm group project (Recommender Systems, Northeastern University).

We design, implement and evaluate a **hybrid recommender** that suggests mutual funds and ETFs to existing investors. It combines collaborative filtering (CF), content-based filtering (CBF) and a hard suitability filter. It is evaluated on a **shared synthetic dataset** (10,000 users × 600 funds) with a known latent structure, so we can check whether the model recovers the ground truth.

- Tooling: `numpy` + `matplotlib` only. The final notebook runs in Google Colab with no setup.
- Deliverables: one end-to-end notebook, an 800–1,000 word report, and a 12-slide deck (3 slides per member).

## Team and ownership

| Member | Role | Code lives in | Report section | Slides |
|---|---|---|---|---|
| **Bijay** | Core engine: CF, CBF, hybrid, suitability filter, tuning, integration | `src/engines/` | System Design Justification (~300 words) | 3 |
| **Guanglei** | Experimental setup and problem framing | `src/data_split/` | Problem Framing (~150 words) + theory mapping + APA references | 3 |
| **Khushi** | Feature matrix, popularity baseline, failure-mode audit | `src/features/` | Limitation Analysis (~200 words) | 3 |
| **Jiahe** | Metrics, experiment runner, sweeps, plots | `src/evaluation/` | Evaluation Results (~250 words) | 3 |

Each member has a detailed task checklist in [`docs/team_roles.md`](docs/team_roles.md).

## Repository layout

```
.
├── README.md               <- you are here
├── CONTRIBUTING.md         <- team rules, branching, how to hand off work
├── requirements.txt        <- numpy, matplotlib
├── data/                   <- shared dataset (see data/README.md)
├── docs/
│   ├── project_overview.md <- problem, constraints, system design
│   ├── data_contract.md    <- agreed array names, shapes, meanings (READ FIRST)
│   ├── evaluation_plan.md  <- configs A–E, metrics, failure modes
│   ├── workflow.md         <- 8-step plan and 6 phases
│   ├── team_roles.md       <- per-member tasks and checklists
│   ├── risks.md            <- risks and mitigations
│   └── references.md       <- APA references
├── src/
│   ├── data_split/         <- Guanglei: cold-start holdout, train/val/test split
│   ├── features/           <- Khushi: fund features F, popularity baseline
│   ├── engines/            <- Bijay: CF, CBF, hybrid, suitability filter
│   └── evaluation/         <- Jiahe: metrics, runner, sweeps, plots
├── tests/                  <- toy-array tests for each module
├── notebooks/              <- final integrated Colab notebook
├── results/                <- figures/ and tables/ produced by experiments
├── report/
│   ├── Midterm/            <- Phase 1 report (one markdown file per section, PDF and Word)
│   └── Final/              <- Phase 2 Final Capstone report (sections, Word report, individual statement)
└── slides/                 <- slide allocation and speaker notes
```

## System at a glance

Switching-then-cascade hybrid (Burke, 2002):

1. **Signal construction**: position-weighted implicit score (holdings > purchases > watchlist adds).
2. **CF engine**: item-based CF with IUF-weighted adjusted cosine (600 × 600 similarity). A user-based variant restricted to risk-profile neighbors, computed in chunks, serves as a comparison.
3. **CBF engine**: fund feature vectors with a decayed, position-weighted user profile. It covers cold-start funds.
4. **Hybrid logic**: switch to CBF when a user or fund has fewer than a threshold number of interactions. Otherwise, cascade CF candidates re-ranked by CBF similarity.
5. **Suitability filter**: hard risk-level compatibility filter applied before the final top-K.

Evaluation compares five configurations on identical splits: **A** popularity, **B** item-CF plain cosine, **C** item-CF IUF adjusted cosine, **D** CBF only, **E** full hybrid + suitability. Details are in [`docs/evaluation_plan.md`](docs/evaluation_plan.md).

## Quick start

```bash
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
```

1. Read [`docs/data_contract.md`](docs/data_contract.md). All modules must follow it.
2. Put the shared data file in `data/` (see `data/README.md`).
3. Work only in your own `src/<module>/` folder and your own branch (see `CONTRIBUTING.md`).
4. Test your module on the real data and on toy arrays (`tests/`).

## Deliverables

| Deliverable | File |
|---|---|
| Self-contained Colab notebook, executed (numpy and matplotlib only) | `notebooks/hybrid_fund_recommender.ipynb` |
| 12-slide deck, 3 per member, native charts, speaker notes | `slides/hybrid_fund_recommender.pptx` |
| Midterm report, 902 words of analysis plus an Individual Contributions section, as PDF and Word with figures and table | `report/Midterm/Report_hybrid_fund_recommender.pdf` and `report/Midterm/hybrid_fund_recommender_report.docx` (text in `report/Midterm/full_report.md`, sections in `report/Midterm/0*.md`) |
| Final Capstone report (Phase 2), 1,800 to 2,200 words, Word, plus statement of individual contribution | `report/Final/Report_phase2_fund_recommender.docx`, `report/Final/Individual_Contribution_Bijay.docx` (sections and owners in `report/Final/README.md`) |
| Final Capstone notebook (Phase 2) | `notebooks/phase2_fund_recommender.ipynb` |
| How to submit on Canvas (links, not files) | `docs/submission.md` |

Reproduce the results: `python scripts/tune_on_validation.py`, then `python scripts/run_experiments.py`.

## Two rules that make this work

1. **If you change the name, shape or meaning of any data, tell the whole team immediately.** A data change becomes `data_v2`.
2. **Never tune on the test set.** `k`, shrinkage and the switching threshold are tuned on validation only. The test set is used once for the final results.

## Timeline (six phases)

| # | Phase | Output |
|---|---|---|
| 1 | Scope and agreement | Approved proposal; agreed array names, shapes, seed, file naming |
| 2 | Setup, features, metrics | Splits and plots (Guanglei); `F` and baseline (Khushi); tested metrics (Jiahe) |
| 3 | Core engines | CF and CBF score matrices (Bijay) |
| 4 | Hybrid and integration | Working end-to-end pipeline (Bijay) |
| 5 | Evaluation | Results tables, figures, failure-mode notes (Jiahe, Khushi, Bijay) |
| 6 | Writing and slides | 800–1,000 word report and 12-slide deck (everyone) |

## References

See [`docs/references.md`](docs/references.md).
