# Final Capstone report (Phase 2)

Target: 1,800 to 2,200 words across the six sections, excluding the title, references and the
individual-contributions appendix. Assemble and count with:

    python scripts/assemble_report_phase2.py     # writes full_report_phase2.md, fails if a placeholder is left

Every number comes from `results/phase2/` (test run, `scripts/run_phase2.py`) or
`results/tuned_params_mf.json` / `results/cbf_tuning_results/` (validation), and matches the output of
`notebooks/phase2_fund_recommender.ipynb`. The numbers are frozen: do not edit a number without rerunning both.

| File | Section | Owner(s) | Status |
|---|---|---|---|
| `01_executive_summary.md` | Executive summary | Khushi | Khushi's draft, numbers filled in from the frozen table |
| `02_system_design.md` | System design | Bijay | Done |
| `03_evaluation.md` | Evaluation | Jiahe, Bijay | Draft by Bijay, for Jiahe to review |
| `04_deployment.md` | Deployment (serving, latency, fallbacks, monitoring) | Jiahe (lead), Bijay (serving, latency), Khushi (fallbacks), Guanglei (monitoring) | Draft; fallbacks follow Khushi's chain, monitoring thresholds for Guanglei to review |
| `05_ethics.md` | Ethical risk assessment | Jiahe (lead, regulations), Bijay (mis-selling), Guanglei (concentration) | Draft, for Jiahe to review |
| `06_limitations.md` | Limitations | Khushi | Draft by Bijay, to be merged with Khushi's draft |
| `references.md` | References (APA) | everyone | |

Phase 2 code and results: Config F (`src/engines/mf.py`, Bijay), tuned CBF Dt (`src/engines/cbf_tuned.py`,
Guanglei; results and robustness check in `results/cbf_tuning_results/` and `notebooks/cbf_tuning_experiment.ipynb`),
popularity A (`src/features/popularity.py`, Khushi), test run and paired bootstrap (`scripts/run_phase2.py`).
