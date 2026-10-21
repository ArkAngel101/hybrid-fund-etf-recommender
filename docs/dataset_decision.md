# Dataset: synthetic fund data — RESOLVED, 19 Oct

**Answer: the project uses our own synthetic fund dataset.** The instructor approved it on 19 Oct
("That is great. Go for it!"). Nothing further is open here; this file is the record so the question
is not reopened.

## Why this dataset

The design needs things a generic ratings dataset does not carry: implicit signals (holdings,
purchases, watchlist adds) rather than ratings, investor risk profiles, fund attributes such as asset
class and expense ratio, and new funds with no history. The suitability filter, a hard
risk-compatibility gate, is a real requirement in financial advice and the strongest domain
constraint in the design. It is worth one sentence in the System Design Justification section.

The data is generated with a known latent structure so we can check whether the models recover it.
See `data/README.md` and `src/data_gen/generate_data_v1.py`.

## Where things stand

- `data/data_v1.npz` and `data/data_v1_truth.npz` exist (seed 42) and pass `scripts/check_data_v1.py`.
- Open items for the team are listed at the bottom of `docs/data_contract.md`.
