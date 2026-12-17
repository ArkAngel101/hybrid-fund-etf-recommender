# Team Working Agreement

## Rules

1. **Data contract is law.** Names, shapes and meanings are in `docs/data_contract.md`. Any change must be announced to the whole team immediately and recorded there. Data changes become `data_v2`.
2. **Never tune on the test set.** Tune on `R_val`. `R_test` is used once, for final results.
3. **Never use the truth file as model input.** It is for checking results only.
4. **Stay in your lane.** Edit your own `src/<module>/` folder. If you need something changed in another module, ask the owner.
5. **Test on toy arrays first**, then on the real data, before handing off.

## Git workflow

- `main` always holds working, agreed code. Do not push broken code to it.
- One branch per member: `bijay/engines`, `guanglei/data-split`, `khushi/features`, `jiahe/evaluation`.
- Open a pull request into `main` when a piece is ready; one teammate reviews (the owner of the module that consumes it is a good reviewer).
- Small, frequent commits with clear messages (e.g. `features: encode region one-hot`).
- Do not commit large data files; see `data/README.md`.

## Code conventions

- Only `numpy` and `matplotlib` (the notebook must run in Colab with no setup).
- `float32` arrays; chunk big computations.
- Every public function has a docstring stating input/output shapes.
- Use the shared `SEED` from the data contract; never hard-code other seeds.

## Hand-off checklist (before telling a teammate "it's ready")

- [ ] Output names/shapes match the data contract
- [ ] Runs on the real data without error
- [ ] Toy-array test in `tests/`
- [ ] Docstrings written
- [ ] Teammates notified

## Report and slides

- Each member writes their own section in `report/Midterm/` (midterm) or `report/Final/` (final) within the word budget, and builds their own slides (notes in `slides/`).
- Final merge: check total words (≤ 1,000), consistent APA citations, rehearse together.
