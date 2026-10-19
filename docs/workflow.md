# Workflow: How the Team Works

One recommender system. The full dataset is shared on day 1, we agree on names and sizes, then all four of us build in parallel.

## Eight steps

1. **Data shared on day 1.** Same file, same seed for everyone. True clusters and hidden factors are in a separate file for checking only.
2. **Agree on names and sizes.** See [`data_contract.md`](data_contract.md).
3. **Everyone builds their own part at the same time** (table below).
4. **Test your own part on the real data.** No size surprises later.
5. **Tune on validation only.** Test set used once.
6. **One short integration session.** Bijay assembles all pieces into one notebook. Names and shapes already match, so this takes hours, not days.
7. **Run the experiments.** Jiahe runs configurations A–E on the same data and the same ~2,000-user sample. Khushi audits results against known failure modes.
8. **Write and present.** Everyone writes their own section and slides; merge, check word count, rehearse, submit together.

## What each person does while waiting for others

| Who | Builds | Placeholder while waiting |
|---|---|---|
| Bijay | CF engine, CBF engine, hybrid, tuning, integration | Starts with CF; uses simple placeholder features for CBF until Khushi's `F` is ready |
| Guanglei | Cold-start holdout, train/val/test split, sanity plots | Needs only the data file. Others use a quick temporary split until the real one is ready |
| Khushi | Fund feature table `F`, popularity baseline, failure-mode audit | Needs only the data file |
| Jiahe | Metrics, experiment runner, activity breakdown, sweeps, plots | Tests with popularity baseline and random recommendations until real ones arrive |

## Six phases

| # | Phase | Key activities | Output |
|---|---|---|---|
| 1 | Scope and agreement | Confirm domain, finalize proposal, agree on array names, shapes, seed, file naming | Approved proposal; agreed names and shapes |
| 2 | Setup, features, metrics | Cold-start holdout, split utility, sanity plots (Guanglei); `F` and baseline (Khushi); metric functions tested on toy data (Jiahe) | Splits, plots, `F`, baseline, tested metrics |
| 3 | Core engines | CF engine (plain and IUF adjusted cosine, shrinkage, risk-restricted neighbors); CBF engine with decayed user profile | CF and CBF score matrices |
| 4 | Hybrid and integration | Switching-then-cascade hybrid, suitability filter, tuning on validation, connect all modules | Working end-to-end pipeline |
| 5 | Evaluation | Run A–E on fixed sample, activity breakdown, sweeps, plots (Jiahe); failure-mode audit (Khushi); review hybrid behavior (Bijay) | Results tables, figures, failure-mode notes |
| 6 | Writing and slides | Each member writes their section and slides; merge, check word count, rehearse | Report (800–1,000 words); 12-slide deck |

## Two rules

1. If you change the name, shape or meaning of any data, tell the whole team immediately.
2. Never tune on the test set.
