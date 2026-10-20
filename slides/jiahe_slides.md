# Jiahe — slides 8, 9, 12

Numbering follows `slides/README.md`: 8 Evaluation setup, 9 Results, 12 Conclusion.

⚠ **Every number on these slides is from the MovieLens prototype**
(`notebooks/evaluation_prototype_ml100k.executed.ipynb`), and the engines behind them are
placeholders, not Bijay's. Two things have to land before this deck is real: the dataset
question in `docs/dataset_decision.md`, and the actual score matrices. The **structure** of
all three slides survives either answer; the numbers do not.

Do not bake numbers into images yet.

---

## Slide 8 — Evaluation setup

**Title:** One split, one threshold, six metrics

- **Split:** per-user holdout, train / validation / test. Tuning happens on validation only;
  test is touched once.
- **Sample:** a fixed random sample of ~2,000 test users. Size and seed are printed with
  every table.
- **List length:** k = 10
- **Six metrics, three dimensions** — the point of the table is the trade, so one dimension
  alone cannot carry it:

| dimension | metrics |
|---|---|
| relevance | Precision@10, Recall@10, NDCG@10 |
| reach | catalog coverage, cold-item recall |
| diversity | novelty, intra-list diversity |

- **Two references, not configurations:** random, and "recommend what most people picked"

> **Speaker note.** One thing only: every configuration uses the same split, the same
> threshold, the same k and the same users. Change any one of them and the table on the next
> slide stops being comparable, and nothing in the numbers would tell you.
>
> The two references are there so the absolute values mean something. Without them, 0.15 is
> a number that could be excellent or terrible.

---

## Slide 9 — Results

**Title:** Five configurations, one split

| config | Precision@10 | Coverage | Novelty | ILD@10 |
|---|---|---|---|---|
| A popularity | 0.0735 | 0.05 | 1.45 | 0.68 |
| **B item CF, plain cosine** | **0.1527** | 0.29 | 2.26 | 0.70 |
| C item CF, IUF adjusted cosine | 0.0783 | 0.57 | 4.55 | 0.71 |
| D CBF only | 0.0102 | 0.46 | 5.58 | **0.10** |
| E hybrid | 0.0690 | **0.60** | 4.82 | 0.43 |
| *— random* | *0.0029* | *1.00* | *5.70* | *0.77* |

Three readings, one line each on the slide:

1. **B wins on accuracy** — 0.1527, more than twice the popularity baseline
2. **C buys reach with accuracy** — down-weighting popular items halves precision, but
   coverage roughly doubles (0.29 → 0.57) and novelty doubles (2.26 → 4.55)
3. **D's ILD of 0.10 is the ceiling of the features** — when the item representation cannot
   separate items of the same kind, no user profile can rank between them

> **Speaker note.** Not a leaderboard. B wins on accuracy, E on reach, C sits between them.
> Which is "best" depends on what the product is for, and that is the trade-off discussion
> the rubric asks for.
>
> If we reported only precision, C would read as a regression. With coverage and novelty
> beside it, C is a deliberate purchase. That is the argument for reporting all three
> dimensions, and it is worth saying out loud.

---

## Slide 12 — Conclusion

**Title:** What the evaluation establishes, and what it does not

**Establishes**

- The three dimensions move against each other, and the size of the trade is measurable —
  not a hedge, a number
- The best accuracy came from the *simplest* similarity. The more sophisticated one was
  better on reach. Sophistication bought something, just not the thing it is usually sold on
- Every claim is reproducible: one split, one seed, one sample size, all recorded

**Does not establish**

- Anything about a dimension the data cannot express. Where the dataset leaves a dimension
  unmeasurable, we report it as unmeasured and say why, rather than printing a zero that
  looks like a finding
- Anything about live behaviour. These are offline metrics on held-out history, and a
  held-out interaction is a weak proxy for a decision someone would actually make

> **Speaker note.** Close on the second list. The easiest way to lose credibility in a
> results talk is to claim the metric covers something it does not, and an evaluator who
> names its own blind spots is a stronger argument than one that reports six confident
> numbers.
>
> If asked how we know the implementation is right: the framework caught a bug in our own
> prototype. Two ways of aggregating neighbour scores in item-based CF differ by a factor of
> fifty in Precision@10, and only one of them is right for ranking. That comparison is in the
> notebook, sections 6 and 7.

---

## Hand-off to Khushi — slides 10 and 11

Material that came out of the evaluation but belongs to the failure-mode and limitations
slides, which are Khushi's. Taking it would be reaching into another lane, so it is here
instead:

- **Popularity bias, quantified.** Config A reaches 0.0735 while touching 5% of the
  catalogue. High precision with no personalisation at all — the clearest statement of the
  bias we have.
- **Representation ceiling.** D's 0.0102 precision and 0.10 ILD are two readings of the same
  thing, and the second is what makes the first diagnosable.
- **Sparsity.** `breakdowns.by_activity_level()` produces precision per activity stratum. CF
  falling off in the low-activity band is sparsity; CF flat and low everywhere is not, and
  more data would not fix it.
- **Cold start.** Whether this is measurable at all depends on the dataset — on the fund
  data it should be, with ~60 cold funds; on MovieLens it was not. Check the user count that
  `cold_fund_recall()` returns before quoting the value.
