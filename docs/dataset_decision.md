# Dataset: synthetic fund data — RESOLVED, 19 Oct

**Answer: the synthetic fund dataset is approved.** Bijay asked Sanyal directly on 19 Oct at
20:09; the reply was "That is great. Go for it!"

The question was whether the project had to use the MovieLens 100K data from Module 5. It does
not. Nothing further is open here, and this file stays as the record so nobody reopens it.

## What was asked

Bijay's mail set out the case: implicit signals (holdings, purchases, watchlist adds) rather
than ratings, investor risk profiles, fund attributes such as asset class and expense ratio,
and new funds with no history — none of which MovieLens carries. It proposed roughly 10,000
users and 600 funds, generated so the true structure is known and recoverable, compared across
at least five configurations on Precision@K, Recall@K, NDCG@K, coverage, novelty and
cold-start recall. It also offered to run the same methods on MovieLens as a cross-check.

Sanyal approved without conditions.

## Why it mattered, kept for the report

This is usable material for the design-justification section, which is the heaviest criterion
at 30% and asks for the design to be justified "with specific reference to **domain
constraints**, data requirements and the theoretical properties covered in Modules 1-6".

The suitability filter is the constraint that makes this project's design argument concrete: a
hard risk-compatibility gate is a real requirement in financial advice, not a modelling
flourish. MovieLens has no column that corresponds to it. That is the reason the fund framing
was worth defending rather than a preference about subject matter, and it is worth one sentence
in the report.

## Consequences

**The MovieLens material in this branch is development scaffolding, and stays labelled as such.**

- `notebooks/evaluation_prototype_ml100k*.ipynb` — evaluation prototype. Its first cell says
  none of its numbers transfer. Still worth reading for sections 6 and 7: two ways of
  aggregating neighbour scores in item-based CF differ by a factor of fifty in Precision@10,
  and only one is right for top-N ranking.
- `src/engines/dev_data_ml100k.py` and `docs/dev_data_ml100k.md` — Bijay's stand-in adapter, on
  the same footing and documented the same way.
- `report/03_evaluation_results.md` — currently a draft written against MovieLens numbers, with
  a provenance comment saying so. **It gets rewritten from the fund run.** The structure holds;
  every figure in it changes.
- `slides/jiahe_slides.md` — same. Structure holds, numbers do not. Do not bake numbers into
  images until the fund run exists.

**The offer to cross-check on MovieLens was made in the mail.** If there is time at the end,
running the same five configurations on the dev adapter and reporting the comparison is a free
robustness point. If there is not, nothing was promised as a deliverable.

## What is now on the critical path instead

The fund dataset itself does not exist. `data/` holds a `.gitkeep` and a README, and
`docs/data_contract.md` still lists `SEED` as TBD along with the file format, the
`fund_attributes` keys, the interaction weights, the risk scale and the tuning grids.

Both engines and evaluation are written against the contract and run today only on the
MovieLens stand-in. Neither can produce a reportable number until the generator exists and the
open items in the contract are settled. That is the thing blocking everyone, and it is not
owned by anyone in `docs/team_roles.md`.
