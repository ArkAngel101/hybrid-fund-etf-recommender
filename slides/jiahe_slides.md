# Jiahe — 3 分钟演讲稿（第 8、9、12 页）

约 420 词。正常语速 3 分钟。**不要背**，每段开头那句是锚点，中间按意思说。
数字一个都不能改——全部来自 `results/tables/configs_unfiltered.csv`，seed 42。

---

## 第 8 页 — How we evaluated  ⏱ 0:00–0:45

My part is the evaluation, and I want to start with the one thing that makes the next table
readable at all: every configuration you are about to see ran on the same split, the same
fixed sample of two thousand test users, the same k of ten, and the same seed. If any one of
those differed between two rows, the rows would not be comparable — and nothing in the numbers
would tell you.

We report six metrics across three dimensions: relevance, reach, and diversity. That is
deliberate. One dimension cannot show a trade-off, and the trade-off turned out to be the
finding.

We also report two references that are not configurations — random selection, and
recommending whatever most investors hold. Without them, a precision of 0.03 is a number with
no scale. Tuning happened on validation only. The test set was read once.

---

## 第 9 页 — Results  ⏱ 0:45–2:10

Here are the five configurations. I would ask you not to read this as a leaderboard, and I
want to make two claims rather than six.

**The first claim is a negative one.** Configuration C, collaborative filtering with adjusted
cosine and inverse user frequency, is highest on all three relevance metrics — Precision at
ten of 0.0372, against 0.0299 for the popularity baseline. But the two-standard-error band on
these figures is about 0.0085, and that gap is 0.0073. So A, B, C and E are not separable on
accuracy, and I am not going to stand here and tell you personalisation won. On this data,
with this sample, it did not win by a margin we can resolve.

**The second claim is where the result actually is.** Those configurations are obviously
different — just not on accuracy. The baseline earns its 0.0299 while touching under three
percent of the catalogue. The hybrid reaches eighty-eight percent at the same accuracy. And
cold-start recall is exactly zero for every collaborative configuration — not small, exactly
zero, because a fund with no training history has no neighbours. Content-based filtering
reaches 0.087 there, and the hybrid 0.044 — 0.062 once the suitability filter is on. Those are not noise; they are structural.

So the honest summary is: accuracy did not separate our systems, and everything else did.

---

## 第 12 页 — Conclusion  ⏱ 2:10–3:00

Two short lists to close.

What the evaluation establishes: the three dimensions move against each other and the size of
the trade is measurable; the hybrid serves eighty-eight percent of the catalogue and reaches
cold funds at the baseline's accuracy; and every number is reproducible from one dataset, one
split, one seed, all recorded.

What it does not establish: that personalisation beats popularity on accuracy — I have said
that twice because it is the claim we most wanted to make and could not. And nothing about
live behaviour. These are offline metrics on held-out history, and a held-out interaction is
a weak proxy for a decision somebody would actually make.

I will stop there.

---

## 可能被问到的三个问题

**"你们怎么知道实现是对的？"**
> The evaluation framework caught two bugs in our own code. One was an aggregation choice in
> item-based CF worth a factor of fifty in precision — a rating predictor used as a ranker.
> The other was a suitability mask that was silently pairing each user with a different
> user's eligible funds; it read a test case as 1.0 where the answer was 0.5, and raised
> nothing. Both were found by a metric disagreeing with an expectation, which is what the
> framework is for.

**"为什么不直接报准确率？"**
> Because configuration A would then look competitive, and it reaches under three percent
> of the catalogue. Accuracy alone would have hidden the only difference that matters here.

**"合成数据有什么问题？"**
> Absolute values describe our generator, so only the ordering should travel. We also have one
> split at one seed, which is why the noise band is on the slide — differences under about
> 0.0075 in precision are unresolved, not real.
