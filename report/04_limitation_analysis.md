# Limitation Analysis

**Author:** Khushi · **Budget:** ~200 words

<!-- Draft from the data_v1 run, 21 Oct. Owner please edit freely. -->

Four failure modes are visible in the table. Popularity bias is the clearest: configuration A
earns competitive accuracy from 2.7 percent of the catalogue, which is what makes accuracy
alone an inadequate report. Sparsity appears in the activity breakdown, where collaborative
accuracy depends on interaction count and the baseline does not. Cold start is structural, not
tunable — the zero is exact for every collaborative configuration. Over-specialisation shows in
intra-list diversity, where content-based filtering returns 0.079 against 0.592 for the
baseline, meaning its ten suggestions are near-duplicates of each other.

The sweep on the hybrid's switching threshold exposes a tension we did not resolve. Precision
falls from 0.0334 to 0.0209 as the threshold rises from 3 to 9, while cold-start recall climbs
from 0.0756 to 0.0914, so the content-based path buys coverage at a real accuracy cost and the best
setting depends on which the business wants.

Two limits are ours rather than the methods'. The data is synthetic, so absolute values
describe our generator and only the relative ordering should travel. And every number comes
from a single split at one seed; the 2SE bands are reported for that reason, and differences
smaller than roughly 0.0085 in precision should be treated as unresolved rather than real.

---
