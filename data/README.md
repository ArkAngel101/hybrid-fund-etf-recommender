# Data

The team works from **one shared synthetic dataset** (10,000 users × 600 funds), provided to all members before work begins so every result is comparable.

Place the files here (names TBD, see `docs/data_contract.md`):

| File | Use |
|---|---|
| `data_v1.npz` (proposed) | Model inputs: `R`, `fund_attributes`, `risk_level` |
| `data_v1_truth.npz` (proposed) | True clusters and hidden factors. **Checking results only; never model input.** |

If the data ever changes, it becomes `data_v2` and everyone is told.

Data files are git-ignored by default (see `.gitignore`). If the files are small enough, the team may agree to commit them instead; share them through the team drive in the meantime.
