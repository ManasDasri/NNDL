# 12 · Results

[← Deployment](11-deployment.md) · [Index](README.md) · [Next: Run it yourself →](13-run-it-yourself.md)

Status as of the last update. This chapter separates **what has been measured**
from **what has not**, because a handbook that blurs the two is worse than no
handbook.

## What is measured

Mean ± standard deviation over seeds, on the 69 held-out test contracts.

| Model | Window F1 | Window AP | Document F1 | Document AP | Runs |
|---|---:|---:|---:|---:|---|
| TextCNN | 0.642 ± 0.008 | 0.687 ± 0.003 | 0.831 ± 0.009 | 0.899 ± 0.007 | 3 seeds |
| BERT | 0.701 ± 0.010 | 0.735 ± 0.014 | 0.870 ± 0.027 | 0.918 ± 0.012 | 3 seeds |
| **Legal-BERT** | **0.726 ± 0.034** | **0.788 ± 0.002** | **0.900 ± 0.020** | **0.947 ± 0.014** | 3 seeds |
| Longformer | 0.778† | 0.797† | 0.879 | 0.906 | 1 run |

Document scores use noisy-OR pooling, with thresholds tuned on validation.
†Longformer's window scores are on 2,600-word windows and are not comparable
with the 300-word rows; compare the document columns.

BERT and Legal-BERT are seeds 42, 1 and 2 from one Kaggle session (notebook 3).
Longformer is one Kaggle run of notebook 4. The CNN is the same three seeds
trained on a Mac; notebook 3 also trains seed 42 on Kaggle, which scored 0.667
window and 0.848 document F1 against the Mac's 0.650 and 0.821. Every run's full
classification report is in
[docs/classification-reports.md](../docs/classification-reports.md), and the
executed notebooks, with their charts, are in [`results/`](../results).

### What changed in December 2026

Every number above comes from models retrained after four fixes: one clause in two
overlapping windows counts once, near-copied contracts no longer sit on both sides
of the split, tied cut-offs use the middle value, and the seed is set before the
model is built. Details are in [docs/weak-points.md](../docs/weak-points.md).

| Model | Document F1 before | after | Window F1 before | after |
|---|---:|---:|---:|---:|
| TextCNN | 0.834 | 0.831 | 0.658 | 0.642 |
| BERT | 0.861 | 0.870 | 0.697 | 0.701 |
| Legal-BERT | 0.883 | 0.900 | 0.744 | 0.726 |
| Longformer (2 runs, then 1) | 0.831 | 0.879 | 0.743 | 0.778 |

The test set changed too, from 76 contracts to 69, so these are not like-for-like
and are not evidence that the fixes raised the scores. The one direct check, the
same published CNN on the same 76 contracts, moved from 0.846 to 0.854, which is
inside the noise.

### CNN, per class

Test split: 3,192 windows from 69 contracts never seen in training. Mean of three
seeds.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Insurance | 0.768 | 0.876 | **0.818** | 70 |
| License Grant | 0.698 | 0.810 | **0.749** | 135 |
| Cap on Liability | 0.727 | 0.768 | **0.746** | 102 |
| Audit Rights | 0.604 | 0.814 | **0.693** | 86 |
| Termination for Convenience | 0.534 | 0.569 | **0.549** | 48 |
| Non-Compete | 0.535 | 0.234 | **0.298** | 57 |

## Problem 1 — answered: legal pretraining helps, mostly on one label

BERT and Legal-BERT differ only in what they were pretrained on, so this is the
cleanest comparison in the project.

**Legal-BERT ranks clauses better, by more than the noise.** Window AP is
0.788 ± 0.002 against 0.735 ± 0.014 (+0.052), and document AP 0.947 ± 0.014
against 0.918 ± 0.012 (+0.029). Every Legal-BERT run beats every BERT run on both,
though at document level only just (0.932 against 0.931).

**On F1 the lead is inside the noise.** +0.025 at window level and +0.030 at
document level, and the runs overlap on both. One Legal-BERT seed scored 0.687
window F1, below all three BERT runs.

| Label (window level, mean of 3 seeds) | BERT F1 | Legal-BERT F1 | Difference | Pairs won, F1 | AP difference | Pairs won, AP |
|---|---:|---:|---:|---:|---:|---:|
| Termination for Convenience | 0.511 | 0.730 | **+0.219** | 9 of 9 | **+0.250** | 9 of 9 |
| License Grant | 0.778 | 0.788 | +0.010 | 6 of 9 | +0.013 | 6 of 9 |
| Insurance | 0.865 | 0.855 | −0.011 | 3 of 9 | +0.013 | 7 of 9 |
| Non-Compete | 0.547 | 0.535 | −0.012 | 4 of 9 | +0.015 | 5 of 9 |
| Audit Rights | 0.733 | 0.719 | −0.014 | 3 of 9 | +0.003 | 5 of 9 |
| Cap on Liability | 0.770 | 0.730 | −0.041 | 4 of 9 | +0.019 | 7 of 9 |

("Pairs" compares each of Legal-BERT's three runs with each of BERT's three.)

**Termination for Convenience is nearly the whole effect.** Without it, the
average window AP lead falls from +0.052 to +0.013 and the window F1 lead becomes
a deficit of 0.014. At document level its F1 goes from 0.634 to 0.807; the other
five labels average a gain of 0.002.

**The per-label prediction only partly holds.** Legal pretraining was expected to
help on labels written in legal phrasing and least on Insurance. Termination for
Convenience fits. The runs before the December fixes also showed gains on Cap on
Liability (+0.077) and License Grant (+0.056), won in every pairing. Neither
repeated, which is a warning about how much three seeds can prove.

> **Conclusion.** Pretraining on legal text helps, mainly by making Termination
> for Convenience much easier to find. On the other five labels there is no clear
> difference.

### How the answer has moved

This is the third version of this section. One run each said "no advantage". Three
seeds each said Legal-BERT led by +0.047 window F1 across several labels. Retrained
on the corrected split, the lead on ranking stands, and the lead on Termination for
Convenience has grown, but the rest has gone. Termination for Convenience is the
one label Legal-BERT has won on in every session.

## Pretrained models beat the CNN

Legal-BERT is +0.084 window F1 and +0.069 document F1 above the CNN; BERT +0.059
and +0.038. The largest gain in window F1 is on the weakest label: **Non-Compete,
0.298 → 0.547 (BERT) and 0.535 (Legal-BERT).** One caution: BERT's lowest document
F1 (0.843) is about level with the best CNN runs (0.838 on the Mac, 0.848 on
Kaggle).

## Problem 2 — answered: no clear benefit from longer context

BERT reads 300-word windows, Longformer 2,600-word ones. Only the contract-level
scores compare fairly: Longformer's test set is 313 windows against BERT's 3,192,
and a window nine times larger is far likelier to contain a clause, so its window
F1 measures a different task.

| Model | Window | Document F1 | Range | Document AP | Range |
|---|---:|---:|---:|---:|---:|
| TextCNN | 300 words | 0.831 | 0.821–0.838 | 0.899 | 0.894–0.907 |
| BERT | 300 words | 0.870 | 0.843–0.897 | 0.918 | 0.907–0.931 |
| **Legal-BERT** | 300 words | **0.900** | 0.887–0.923 | **0.947** | 0.932–0.960 |
| Longformer (1 run) | 2,600 words | 0.879 | — | 0.906 | — |

Longformer lands inside BERT's range on F1, level with BERT's lowest run on AP, and
below every Legal-BERT run on both. It beats every CNN run on F1.

**This is weaker evidence than the other rows.** It is a single run. The two runs
before the December fixes scored 0.834 and 0.828, below every BERT run, on the old
test set. The split, the pooling and the seeding all changed at once, so what moved
the score is not known.

It also may not be finished. Those earlier runs peaked at epoch 7 and stopped. This
one was still at its best on the last epoch allowed:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val F1 | 0.376 | 0.479 | 0.555 | 0.714 | 0.724 | 0.722 | 0.750 | 0.727 | 0.756 | **0.771** |

### Where it won and lost, per label

Document F1: License Grant 0.988, Audit Rights 0.955, Cap on Liability 0.951,
Insurance 0.949, Non-Compete 0.744, Termination for Convenience 0.684. It does about
as well as the others on the four easy labels. On Termination for Convenience it finds
almost every clause (recall 0.929) but only about half its flags are right
(precision 0.542). That clause is typically one or two sentences, a small part of a
2,600-word window.

### What it cost

149M parameters against 110M, ten epochs against three, and batch size 1 with
gradient checkpointing to fit a T4. The run took about four hours.

> **Conclusion.** With 368 training contracts, 2,600-word windows did not clearly
> beat 300-word ones, and did not reach Legal-BERT. Larger windows also leave ten
> times fewer training examples, each with a vaguer label, and this experiment
> cannot separate that from the effect of context. More seeds and more epochs would
> settle it better.

## What the CNN results already tell us

### Rarity predicts difficulty, almost exactly

Rank the labels by frequency and by F1 and you get nearly the same order:

| Label | Window rate | F1 |
|---|---:|---:|
| License Grant | 4.24% | 0.749 |
| Cap on Liability | 3.57% | 0.746 |
| Audit Rights | 2.95% | 0.693 |
| Insurance | 2.00% | 0.818 |
| Termination for Convenience | 1.51% | 0.549 |
| Non-Compete | 1.50% | 0.298 |

That suggested the bottleneck was **data volume**, not architecture, and
predicted that a bigger model would not help much on Non-Compete.

**The transformer runs refuted that.** BERT lifted Non-Compete from 0.298 to
0.547, the largest gain on any label. The bottleneck was not the 301 positive
windows themselves but how much a model had to learn from them: a pretrained
model arrives already knowing English, so it needs fewer examples to recognise
the clause. Rarity still matters: the two rarest labels are BERT's two weakest.

### Insurance is the informative exception

Insurance beats its frequency: 2.00% of windows, yet the best F1 at 0.818.

Why? Its vocabulary is unambiguous. "Shall maintain insurance", "additional
insured", "certificate of insurance" — these phrases appear almost nowhere else.
Compare Non-Compete, whose language ("shall not engage", "restricted
activities") overlaps heavily with ordinary contractual obligations.

**Signal clarity matters as much as frequency.** It also set up a prediction
for Problem 1: Legal-BERT should help *least* on Insurance. It gained nothing
there in F1 (−0.011), but neither did four of the other labels, so this does not
single Insurance out.

### The model confuses "liability" with "liability"

From [chapter 10](10-interpretability-and-demo.md): asked why it flagged Cap on
Liability, the model returns the same `product liability insurance` phrases it
uses for Insurance. It is keying on the shared word rather than on capping
language like "in no event shall".

This is a specific, fixable weakness, found by interpretability rather than
guesswork.

### Pooling to document level is worth 0.17–0.19

CNN 0.642 → 0.831, BERT 0.701 → 0.870, Legal-BERT 0.726 → 0.900 (three-seed
means), and Longformer 0.778 → 0.879 from only ~4 windows per contract. The
existential question — *does this contract contain the clause anywhere* — is
genuinely easier than localising every instance, and noisy-OR pooling exploits
that on transformer predictions as well as on the CNN's.

## The caveat that governs every number here

> **Two identical runs produced 0.633 and 0.663.**

Two causes: the seed was set after the model was built (fixed in December 2026),
and floating-point rounding on the GPU, which remains. So a difference smaller than
about **0.03 macro F1 is not evidence of anything**, and seeds can differ by more:
Legal-BERT's three window F1 scores span 0.059.

This was written down **before** the transformer results existed, with the
rule that a single-run difference of 0.02 would be reported as within variance
rather than as a finding, and settled with more seeds.

## What is left

1. **More Longformer seeds, with more than ten epochs.** One run is not enough to rank it against BERT.
2. **Download the model weights from Kaggle** (each notebook's Output tab) and publish them with `legal-risk-export-hf`. The Hub has the CNN only.
3. **Windows that hold only part of a clause.** 331 training windows contain part of a clause, too little to be labelled, so training treats them as containing nothing.
4. Optional: a legal-pretrained long-context model on a GPU large enough for real batches.

---

[← Deployment](11-deployment.md) · [Index](README.md) · [Next: Run it yourself →](13-run-it-yourself.md)
