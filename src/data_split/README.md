# Data Split and Sanity Checks

Owner: Guanglei Han

## Final project settings

- Dataset: `data_v1`
- Seed: `42`
- Official interaction matrix: `R`, shape `(10000, 600)`, `float32`
- Cold-start funds: `60`
- Cold selection: stratified by `fund_risk` and popularity tercile
- Popularity definition: number of users per fund
- Per-user warm holdout: 20% validation / 20% test using `floor`
- Cold funds have zero training interactions

## Produced interface

- `R_train`: `(10000, 600)`, `float32`
- `R_val`: `(10000, 600)`, `float32`
- `R_test`: `(10000, 600)`, `float32`
- `cold_flags`: `(600,)`, `bool`

## Commands

```bash
python tests/test_splits.py
python tests/test_sanity_plots.py
python scripts/build_official_split.py
python scripts/generate_sanity_plots.py
```

`build_official_split.py` creates:

- `data/splits_v1.npz`
- `results/official_split_summary.json`

`generate_sanity_plots.py` creates:

- `results/figures/data_sparsity.png`
- `results/figures/fund_popularity.png`
- `results/figures/risk_cluster_structure.png`
- `results/data_sanity_summary.json`

The old temporary split must not be used for final evaluation.


## Jiahe compatibility

`src.data_split.splits` exports `SEED = 42`, and `validate_splits(...)` returns
a dictionary of named Boolean checks because `scripts/run_experiments.py` consumes
that interface directly. The canonical split remains Guanglei's implementation.

After this branch is merged, Jiahe must rerun the A-E evaluation because the earlier
`jiahe/official-run` tables were generated from his temporary split implementation.
