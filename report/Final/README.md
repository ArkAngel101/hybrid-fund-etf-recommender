# Final Capstone report (Phase 2)

**Submitted report:** `14.6 Final Capstone Project.docx`. It was edited in Word from the draft these
section files build: it adds the title page and links, and keeps only Bijay's contribution section
(the section files still hold the team appendix). If you change wording, change both.

Target: 1,800 to 2,200 words across the six sections, excluding the title, references and the
individual-contributions appendix. Assemble and count with:

    python scripts/assemble_report_phase2.py --docx   # full_report_phase2.md + the two .docx files
    python scripts/check_report_numbers.py       # every number against results/ and the notebook output

Every number comes from `results/phase2/` (test run, `scripts/run_phase2.py`) or
`results/tuned_params_mf.json` / `results/cbf_tuning_results/` (validation), and matches the output of
`notebooks/phase2_fund_recommender.ipynb`. The numbers are frozen: do not edit a number without rerunning both.

| File | Section | Owner(s) | Status |
|---|---|---|---|
| `01_executive_summary.md` | Executive summary | Khushi | Final: Khushi's draft, numbers filled in by Bijay |
| `02_system_design.md` | System design | Bijay | Final |
| `03_evaluation.md` | Evaluation | Jiahe, Bijay | Final (written by Bijay) |
| `04_deployment.md` | Deployment (serving, latency, fallbacks, monitoring) | Jiahe (lead), Bijay (serving, latency), Khushi (fallbacks), Guanglei (monitoring) | Final (written by Bijay; fallbacks follow Khushi's chain) |
| `05_ethics.md` | Ethical risk assessment | Jiahe (lead, regulations), Bijay (mis-selling), Guanglei (concentration) | Final (written by Bijay) |
| `06_limitations.md` | Limitations | Khushi | Final (written by Bijay from Khushi's points) |
| `references.md` | References (APA) | everyone | |
| `07_individual_contributions.md` | Appendix: team reflections (contributions + one lesson each), not counted | everyone | Final; teammates' lessons drafted by Bijay from their work |
| `individual_statement_bijay.md` | Bijay's own statement of contribution (submitted separately) | Bijay | Final |

Phase 2 code and results: Config F (`src/engines/mf.py`, Bijay), tuned CBF Dt (`src/engines/cbf_tuned.py`,
Guanglei; results and robustness check in `results/cbf_tuning_results/` and `notebooks/cbf_tuning_experiment.ipynb`),
popularity A (`src/features/popularity.py`, Khushi), test run and paired bootstrap (`scripts/run_phase2.py`).
