# 9 · Evaluation

[← Training](08-training.md) · [Index](README.md) · [Next: Interpretability and the demo →](10-interpretability-and-demo.md)

**Files:** `metrics.py`, `pooling.py`, `evaluate.py`, `compare.py`

Measuring this model correctly is harder than training it. This chapter contains
two bugs we found in our own evaluation, both of which produced wrong numbers
without any error message.

## What we report, and what we refuse to

**Per class**: precision, recall, F1, average precision, support.
**Aggregate**: macro and micro F1, macro average precision.
**Never**: accuracy.

Accuracy is excluded on principle. An all-negative model scores above 95% on
every label here. Publishing it would be flattering and meaningless.

**Average precision** is worth knowing: it summarises performance across *all*
thresholds at once, so it is threshold-free. That makes it the stable number
when thresholds are in question — and it is how we confirmed the second bug
below.

## Thresholds

A sigmoid gives 0.73; you need a cutoff. We tune one **per label**, choosing
whichever value maximises F1.

Ours, from the demo's CNN:

| Label | Threshold |
|---|---:|
| Non-Compete | 0.29 |
| Cap on Liability | 0.60 |
| Termination for Convenience | 0.62 |
| Audit Rights | 0.70 |
| License Grant | 0.71 |
| Insurance | 0.73 |

None sits at 0.5, and Non-Compete is far below the rest. A single global cutoff
would suit some labels and hurt others. They also move between seeds, because
each is tuned on a small validation set.

> **The rule that makes this legitimate: tune on validation, apply to test.**
> Tuning thresholds on the test set means fitting your decision boundary to the
> answers, and the resulting number is unreproducible.

This also has a user-interface consequence. In the demo, a label can be flagged
at 0.30 while another is *not* flagged at 0.60. That looks like a bug, so the
interface shows each label's threshold beside its score
([chapter 10](10-interpretability-and-demo.md)).

## Two levels of evaluation

The model classifies **windows**. A user asks about a **contract**. Both are
reported because they answer different questions:

| Level | Question | CNN score |
|---|---|---:|
| Window | Can it recognise a clause in the text in front of it? | 0.642 |
| Document | Does it find the clause somewhere in the contract? | 0.831 |

Document level is the product question. Window level is the harder, more honest
measure of the model. Quoting only one would misrepresent the system — flattering
in one direction, unfair in the other.

## Pooling: window answers → contract verdict

A contract yields ~30 windows and thus 30 sets of predictions. How do you get
one answer?

**Noisy-OR**: every window contributes independent evidence.

The default used to be max-pooling — keep the strongest window, discard the
rest. That has a specific defect. A contract scoring **0.80 and 0.79** in two
windows is indistinguishable from one scoring **0.80 and 0.02**:

| Rule | 0.80 + 0.79 | 0.80 alone | Separates? |
|---|---:|---:|---|
| max | 0.8000 | 0.8000 | **no** |
| **noisy_or** | **0.9761** | **0.8887** | yes |

Two windows independently suggesting a clause is stronger evidence than one.
Max is an order statistic, so everything below the maximum is thrown away.

Noisy-OR treats each window as independent evidence:
`P(present) = 1 − Π(1 − pᵢ)`. Measured on the test split, every rule's constant
and all thresholds calibrated on validation:

| Rule | Document macro F1 | Document macro AP |
|---|---:|---:|
| **noisy_or** | **0.831** | **0.899** |
| max | 0.828 | 0.895 |
| top_k | 0.824 | 0.874 |
| mean | 0.505 | 0.794 |

Mean of three CNN seeds.

**Mean pooling is decisively bad** (0.505), and that result is solid.

**The gap between the serious rules is inside the noise floor.** From max
(0.828) to noisy_or (0.831) is 0.003, and max won on one of the three seeds.
noisy_or is the default because its mechanism matches the task and it has the best
average on the threshold-free metric — not because 0.831 beats 0.828.

### The overlap bug

Independent evidence has to be independent. Neighbouring windows share 100 words,
and about half of the annotated clauses fall in two or more windows, so one clause
was being counted as two witnesses. Now, for each label, only the strongest of any
windows that share text counts. The score barely moves (0.827 before, 0.831 after,
inside the noise), but a contract's score no longer goes up just because a clause
sits near a window's edge.

Two things were tried and rejected, both recorded in
[`docs/pooling.md`](../docs/pooling.md): selecting the rule automatically on
validation (overfits — picks the worst rule), and learning the aggregation
function (lost to noisy_or even with 358 documents to fit on; measured before the
overlap fix).

Document-level thresholds are tuned **separately**, because a pooled maximum is
systematically higher than any single window probability.

---

## The threshold bug

`train_cnn` did not record its validation-tuned thresholds at the top level of
`metrics.json`. The evaluation script's lookup chain fell through to a default
of 0.5.

The result: evaluation reported **0.539** where training reported **0.591** —
*for identical weights.* No error, no warning. Just a quietly different
operating point, and a number that would have gone into the report.

**Fix:** both paths now read `training.json`, which the shared loop writes for
every model. One place thresholds live, and the silent fallback is gone.

**Lesson:** a default that silently substitutes for missing data is a bug
generator. Failing loudly would have taken ten seconds to diagnose.

## The leak we caught

This one was ours, and worse.

The first version of the evaluation tuned document-level thresholds on **the
split it was scoring**. For the test split that means fitting the decision
boundary to the test answers and then reporting the score it produces.

That is leakage. It inflates the number and nobody could reproduce it on new
contracts.

Correcting it moved document macro F1 from **0.840 to 0.773**. That 0.067 was
pure optimistic bias.

> The confirmation that the diagnosis was right: **average precision did not
> move at all** — 0.872 before and after. It is threshold-free, so honest and
> dishonest thresholds cannot change it. Exactly the behaviour you would predict
> if the problem was thresholds and nothing else.

The evaluation output now records which split thresholds were tuned on, so the
provenance travels with the number.

> Both bugs were found by **running the evaluation against a real checkpoint**
> rather than trusting it. Neither would have been caught by reading the code.

---

## Why the comparison is generated

`legal-risk-compare` builds the results table from the run directories
themselves. No number reaches the write-up by being copied by hand, so the
report cannot drift from what was measured. The same applies to the dataset
report.

## Tests

`tests/test_pooling.py` (8) and the metrics portion of `tests/test_model_layer.py`.
The notable ones encode reasoning, so a decision cannot be silently reversed:
mean pooling burying a true positive, tuned thresholds beating a fixed 0.5, and
metrics exposing an all-negative model that accuracy would rate above 95%.

---

[← Training](08-training.md) · [Index](README.md) · [Next: Interpretability and the demo →](10-interpretability-and-demo.md)
