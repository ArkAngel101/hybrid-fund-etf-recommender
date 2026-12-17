# Submission guide (Canvas)

## Final Capstone (Phase 2), due Dec 16

| Item | Where it is | What goes in Canvas |
|---|---|---|
| Report, 1,800 to 2,200 words | `report/Final/14.6 Final Capstone Project.docx` (the submitted version, edited in Word; title page, Colab and GitHub links, and only Bijay's contribution section). `python scripts/assemble_report_phase2.py --docx` builds a draft from the section files as `report/Final/Report_phase2_draft.docx` | Upload the .docx (or its PDF export) |
| Statement of individual contribution | `report/Final/Individual_Contribution_Bijay.docx` (each member submits their own, plus a copy of the report) | Upload with the report |
| Notebook (.ipynb) | `notebooks/phase2_fund_recommender.ipynb` (executed; self-contained, Runtime > Run all takes about 9 minutes) | A Google Colab link, made exactly as described below for the midterm notebook |

The numbers are frozen in `results/phase2/` and the notebook prints the same values. If anything is rerun, rerun
`scripts/tune_mf_on_validation.py`, `scripts/run_phase2.py` and `python scripts/build_notebook_phase2.py --execute`
together, then recheck the report. The rest of this file is the midterm (Phase 1) guide; its Colab and link-testing
steps apply unchanged.

## Midterm (Phase 1)

The instructor grades **links, not uploaded files**: "Uploading the code file or any formal report as a file ... will not be
accepted." Submit a text entry (or a PDF whose text carries clickable links) containing the report text and working links.

## What to submit

| Item | Where it is | What goes in Canvas |
|---|---|---|
| Report, 800 to 1,000 words | `report/Midterm/Report_hybrid_fund_recommender.pdf` (exported from `report/Midterm/hybrid_fund_recommender_report.docx`) (figures, results table, references; 902 words of analysis, 962 with headings and captions, plus a separate Individual Contributions section of about 470 words) | Paste the text from `report/Midterm/full_report.md` into the submission box, and use the PDF if a file is allowed |
| Notebook (.ipynb) | `notebooks/hybrid_fund_recommender.ipynb` | A **Google Colab link** (see below) |
| Slides, 10 to 12 | `slides/hybrid_fund_recommender.pptx` (12 slides) | A **Google Drive / Slides link** |

## Two versions of the notebook and deck exist: submit one consistent set

PR #9 (Jiahe) added `notebooks/AAI6650_Midterm_GroupA.ipynb` and `slides/AAI6650_Midterm_GroupA_slides.pptx`. Those were built on the
engines' **untuned default settings** (k = 50, shrinkage 50, switching threshold 5, blend weight 0.5), so their numbers differ from
the report. The set in this repository's report is:

| Item | File | Basis |
|---|---|---|
| Notebook | `notebooks/hybrid_fund_recommender.ipynb` | parameters tuned on validation, paired bootstrap, same numbers as the report |
| Slides | `slides/hybrid_fund_recommender.pptx` | same run |
| Report | `report/Midterm/Report_hybrid_fund_recommender.pdf` | same run |

Submit this set together. Mixing in the other notebook or deck would put two different sets of numbers in front of the grader.

## Put the links inside the PDF

The submitted PDF is the Word file's export, so add the links there and re-export. (`scripts/build_report_pdf.py` builds an alternative
layout of the same report as `report/Midterm/hybrid_fund_recommender_report.pdf`; after you have the two links it can add them under the title:)

```bash
python scripts/build_report_pdf.py --colab "<COLAB LINK>" --slides "<SLIDES LINK>"
```

## Make the Colab link (the notebook is self-contained, so this is all that is needed)

The repository is private, so Colab cannot open it from GitHub. Use Google Drive:

1. Upload `notebooks/hybrid_fund_recommender.ipynb` to Google Drive.
2. Right-click it, **Open with**, **Google Colaboratory**.
3. In Colab choose **Runtime, Run all**, wait about 3 minutes, and confirm the last cell prints the failure-mode audit with no errors.
   (The notebook already contains saved outputs, so the instructor sees results immediately; running it also proves it works.)
4. **Share**, set General access to **Anyone with the link**, role **Viewer** (or Commenter), and copy the link.

## Make the slides link

Upload `slides/hybrid_fund_recommender.pptx` to Google Drive, **Share**, **Anyone with the link**, **Viewer**, copy the link.
(Optional: right-click, **Open with Google Slides**, then **File, Download, PDF** for a PDF copy.)

## Test the click-ability before submitting

* Open each link in a **private/incognito window** where you are not signed in to your account. If it asks you to sign in or
  to request access, the sharing setting is wrong.
* Open the Colab link and check that the outputs are visible without running anything.
* Paste the text into the Canvas box, use **Preview**, and click each link once from the preview.

## Text to paste (replace the two links)

```
A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App
AAI 6650 Recommender Systems, Midterm Group Project, Group A
Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao

Notebook (Google Colab, Runtime > Run all):  <PASTE COLAB LINK>
Slides (12):                                  <PASTE SLIDES LINK>

<paste the body of report/Midterm/full_report.md here, then the References section>
```
