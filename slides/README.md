# Slides: 12 total, 3 per member, each member presents their own

`hybrid_fund_recommender.pptx` is the deck. Every number on it is read from `results/` by `build_deck.js`, so it cannot
drift from the run. Charts are native PowerPoint charts; every slide has speaker notes; all four names are in the footer
of every slide with the presenter marked.

| # | Slide | Presenter |
|---|---|---|
| 1 | Title | Guanglei |
| 2 | Five domain constraints | Guanglei |
| 3 | Dataset and experimental setup | Guanglei |
| 4 | Hybrid architecture | Bijay |
| 5 | CF and CBF engines | Bijay |
| 6 | Hybrid logic and suitability filter | Bijay |
| 7 | Feature matrix and popularity baseline | Khushi |
| 8 | Evaluation setup | Jiahe |
| 9 | Results | Jiahe |
| 10 | Failure modes | Khushi |
| 11 | Limitations and next steps | Khushi |
| 12 | Conclusion | Jiahe |

## Rebuilding

```bash
python slides/make_assets.py                     # figures in slides/assets/ (3-D latent plot, long tail, similarity)
cd /tmp && npm install pptxgenjs react react-dom react-icons sharp      # once, outside the repo
NODE_PATH=/tmp/node_modules node slides/build_deck.js                    # writes the .pptx

# optional layout check without PowerPoint (measures text with the real Calibri/Cambria files):
DECK_LOG=/tmp/deck_log.json NODE_PATH=/tmp/node_modules node slides/build_deck.js
python scripts/check_deck_layout.py /tmp/deck_log.json
python scripts/render_deck_preview.py /tmp/deck_log.json /tmp/deck_preview   # approximate PNG per slide
```

Order of work if numbers change: `scripts/tune_on_validation.py`, `scripts/run_experiments.py`, `scripts/assemble_report.py`,
`scripts/build_notebook.py --execute`, then the deck.
