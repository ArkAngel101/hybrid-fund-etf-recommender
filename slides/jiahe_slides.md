# Jiahe — slides 8, 9, 12

Numbering follows `slides/README.md`: 8 Evaluation setup, 9 Results, 12 Conclusion.

**Numbers are placeholders (`TBD`) until the data_v1 run exists.** The structure and speaker notes
below are final; fill the tables from the run and do not bake numbers into images before then.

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
| reach | catalog coverage, cold-fund recall |
| diversity | novelty, intra-list diversity |

- **Two references, not configurations:** random, and "recommend what most people picked"

> **Speaker note.** One thing only: every configuration uses the same split, the same
> threshold, the same k and the same users. Change any one of them and the table on the next
> slide stops being comparable, and nothing in the numbers would tell you.
>
> The two references are there so the absolute values mean something. Without them, a
> precision value could be excellent or terrible.

---

## Slide 9 — Results

**Title:** Five configurations, one split

| config | Precision@10 | Coverage | Novelty | ILD@10 | Cold-fund recall |
|---|---|---|---|---|---|
| A popularity | TBD | TBD | TBD | TBD | TBD |
| B item CF, plain cosine | TBD | TBD | TBD | TBD | TBD |
| C item CF, IUF adjusted cosine | TBD | TBD | TBD | TBD | TBD |
| D CBF only | TBD | TBD | TBD | TBD | TBD |
| E hybrid + suitability | TBD | TBD | TBD | TBD | TBD |
| *— random* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

Three readings, one line each on the slide (write them from the run, not before):

1. Which configuration wins on accuracy, and by how much over the popularity baseline
2. What the similarity design choice (B vs C) buys or costs in reach and novelty
3. What the feature representation caps (D's ILD), and what the hybrid recovers on cold funds

> **Speaker note.** Not a leaderboard. Which configuration is "best" depends on what the product
> is for, and that is the trade-off discussion the rubric asks for.
>
> If we reported only precision, a configuration that gives up accuracy for reach would read as a
> regression. With coverage and novelty beside it, it is a deliberate purchase. That is the
> argument for reporting all three dimensions, and it is worth saying out loud.

---

## Slide 12 — Conclusion

**Title:** What the evaluation establishes, and what it does not

**Establishes**

- Whether the three dimensions move against each other, and the size of the trade, as a number
  rather than a hedge
- Which similarity and which hybrid weighting held up across the sensitivity sweep
- Every claim is reproducible: one split, one seed, one sample size, all recorded

**Does not establish**

- Anything about a dimension the data cannot express. Where a dimension is unmeasurable, we
  report it as unmeasured and say why, rather than printing a zero that looks like a finding
- Anything about live behaviour or real markets. The data is synthetic and the metrics are
  offline, on held-out history

> **Speaker note.** Close on the second list. The easiest way to lose credibility in a
> results talk is to claim the metric covers something it does not, and an evaluator who
> names its own blind spots is a stronger argument than one that reports six confident
> numbers.
>
> If asked how we know the implementation is right: the unit tests use hand-computed expected
> values, and the framework was checked against a known structure (the truth file).

---

## Hand-off to Khushi — slides 10 and 11

Material that came out of the evaluation but belongs to the failure-mode and limitations
slides, which are Khushi's. Taking it would be reaching into another lane, so it is here
instead:

- **Popularity bias, quantified.** Config A's accuracy against the share of the catalogue it
  touches: strong accuracy with no personalisation at all is the clearest statement of the bias.
- **Representation ceiling.** D's precision and ILD are two readings of the same thing, and the
  second is what makes the first diagnosable.
- **Sparsity.** `breakdowns.by_activity_level()` produces precision per activity stratum. CF
  falling off in the low-activity band is sparsity; CF flat and low everywhere is not, and
  more data would not fix it.
- **Cold start.** With ~60 cold funds it should be measurable. Check the user count that
  `cold_fund_recall()` returns before quoting the value.
