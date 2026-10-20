# Open question: which dataset does this project use?

**Raised by:** Jiahe, 19 Oct · **Needs:** a team decision, and probably one question to Sanyal
· **Blocks:** nothing yet, but it decides what the report and slides can claim

The scaffold builds on a synthetic fund dataset. Two separate things the instructor has said
point at MovieLens instead. I am not merging them into one account, because they genuinely
disagree — both are quoted below as they stand.

## What the assignment page says

> "Design, implement and present a complete recommender system for **a domain problem of your
> team's choosing**."

That is the brief for assignment 7.3, unchanged as of today. Read alone, it licenses the fund
and ETF framing completely.

## What the instructor has said since

An announcement on 7 Oct, 22:00 EDT, titled *"Movie lens data for mid term uploaded to module 5"*:

> "The movie lens data and a notebook - reading_movielens.ipynb to read the data has been
> uploaded to Module 5."

On its own that is an upload notice. But in the 14 Oct class, opening the midterm logistics:

> "In terms of the midterms, you already have… I've given the announcement, **the data set that
> should be used**."

"The data set that should be used" is not an offer of a resource. Taken with the announcement it
names MovieLens 100K.

The class quote is from a live transcript, so it carries the usual caveat — it is evidence, not
an authoritative text, and transcripts mishear things. But it is specific enough, and the two
sources agree with each other, that it should not be waved away.

## Why this is worth ten minutes now rather than Wednesday

The two choices fail in opposite directions, and neither failure is visible in the numbers.

**If MovieLens was meant to be mandatory** and we submit synthetic fund data, two of the four
grading criteria lose their footing. *Implementation quality* (25%) and *evaluation rigor* (25%)
are both judged on results, and results computed on a dataset the instructor did not sanction
are results he has no way to check against anything.

**If we move to MovieLens**, the cost is not the code — it is the argument. *System design
justification* is the heaviest criterion at 30%, and it asks for the design to be justified
"with specific reference to **domain constraints**, data requirements and the theoretical
properties covered in Modules 1-6". The suitability filter is the strongest domain constraint
this project has: a hard risk-compatibility gate is a real financial-advice requirement, not a
modelling flourish. MovieLens has no column that corresponds to it. I ran into exactly this wall
building the prototype — I left the suitability filter unimplemented there and said so, because
substituting release year or genre for a risk level turns a constraint into decoration.

So the fund framing is not a detour. It is doing real work for the criterion that carries the
most marks, and anyone arguing to drop it should know what is being dropped.

## Three ways out

| | What it means | Costs |
|---|---|---|
| **A. Stay on funds** | Keep everything as scaffolded | Risk that the dataset was an instruction, not an offer |
| **B. Move to MovieLens, keep the architecture** | Same five configs, same metrics, same hybrid; domain becomes film recommendation | Suitability filter has no analogue and comes out; the 30% criterion loses its best example |
| **C. Ask, then decide** | One line to Sanyal today | A few hours |

**C costs almost nothing and removes the guesswork.** He answered an announcement on 16 Oct at
20:59 and has been responsive this week. Something like:

> Our team's midterm builds a mutual fund and ETF recommender on a synthetic dataset rather than
> MovieLens, because the design turns on a risk-suitability constraint that MovieLens has no
> field for. Is that acceptable, or should we use the MovieLens data from Module 5?

## Where I stand, and what I have done about it

I lean toward **MovieLens**, on the narrow ground that an instruction about the dataset is the
kind of thing that is cheap to follow and expensive to have ignored. If we are wrong later, the
switch costs a re-run, not a rewrite.

That position is a reason to ask, not a reason to act alone, so nothing in this branch presumes
it:

- `src/evaluation/` is shape-agnostic. It takes `(n_users, n_items)` and does not care what the
  items are. It already runs at the contract's 10,000 x 600, and it ran at MovieLens's
  943 x 1,682. Whichever way this goes, that code stands.
- `notebooks/evaluation_prototype_ml100k*.ipynb` is labelled a prototype in its first cell and
  states that none of its numbers transfer.
- `report/03_evaluation_results.md` carries a provenance comment naming the dataset its numbers
  came from, so nobody merges it into the final report believing otherwise.

The only thing that has to be rewritten if we stay on funds is prose and numbers. That is an
afternoon, and it is an afternoon better spent after the question is answered than before.
