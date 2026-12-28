# The system, end to end

What exists, what each piece does, and which numbers it produced. This is the
engineer-facing reference; [the handbook](../handbook/README.md) tells the same
story from zero background, and [pooling.md](./pooling.md) and
[model-selection.md](./model-selection.md) go deeper on the two decisions that
needed their own argument.

## The pipeline

```text
CUAD_v1.json
  prepare.py      spans per category + per-document split assignment
  chunking.py     overlapping word windows; a window inherits a label when it
                  overlaps an annotated span by >= 50% of the shorter range
  training.py     one loop, every model: weighted BCE, AMP, early stopping
  evaluate.py     window metrics, then noisy-OR pooling to document metrics
  compare.py / demo.py / export_web.py / export_hf.py
```

Four properties hold across every model, and they are what make the comparisons
mean anything:

| Property | Why |
|---|---|
| Windows measured in **words**, not tokens | Identical boundaries for all four models, so a score gap is a model gap and not a tokenizer gap |
| Splits assigned **per document**, near-copies moved to train, persisted to `splits.json` | Overlapping windows or copied contracts would otherwise straddle train and test |
| Six independent sigmoids + `BCEWithLogitsLoss(pos_weight=…)` | Labels co-occur, so softmax is wrong; positives run 1.5–4.2% so unweighted loss predicts nothing |
| Thresholds tuned per label **on validation only** | Each label has its own positive rate; a single 0.5 cut is arbitrary |

## The models

### TextCNN — the floor

`textcnn.py`. Embedding (128d, learned from 368 contracts) → three parallel
`Conv1d` banks at kernel 3/4/5, 128 filters each → ReLU → max-over-time →
dropout 0.5 → linear to 6 logits. ~4M parameters.

A filter is a literal n-gram detector and max-over-time records *where* it
fired, which is why attribution returns an actual phrase from the contract
rather than a contested attention weight. That is also its job in the project:
a 110M-parameter pretrained encoder that cannot beat convolutions over
embeddings learned from 368 contracts is not earning its cost.

### The three encoders

`pretrained.py` wraps each checkpoint so the training loop calls
`model(**batch)` and gets logits back, exactly as it does for the CNN. One loop,
four models.

| Key | Checkpoint | Max tokens | Window | Overlap | Chunks/contract |
|---|---|---:|---:|---:|---:|
| `bert` | `bert-base-uncased` | 512 | 300 w | 100 w | 37.9 |
| `legal-bert` | `nlpaueb/legal-bert-base-uncased` | 512 | 300 w | 100 w | 37.9 |
| **`longformer`** | `allenai/longformer-base-4096` | 4096 | 2600 w | 400 w | **3.9** |

Window width is sized from a measured ~1.45 subword tokens per word in legal
English. It is the one deliberate difference between models, because it is
bounded by the context window — and that bound is what Problem 2 asks about.

One correction about Longformer worth stating plainly: a wider window produces **fewer, larger**
chunks (3.9 per contract against BERT's 37.9), not smaller ones. Every
chunk-count argument in this repo follows from that direction.

`[CLS]` is given global attention under Longformer. Its local window cannot
pool a sequence on its own, so without this the classification head reads a
position that only ever saw its own neighbourhood.

## Training

`training.py`, one loop for all four models. `TrainingConfig` defaults: 8
epochs, lr 1e-3, batch 32, grad-norm clip 1.0, patience 3, seed 42, `amp="auto"`.
The transformer CLI overrides these to 3 epochs, lr 2e-5, batch 8, grad
accumulation 2, weight decay 0.01, patience 2.

Three details that are easy to get wrong:

- **Mixed precision is CUDA-only.** `autocast` + `GradScaler` give 2–3× on a T4
  at no measurable cost; MPS and CPU autocast are unsupported or slower, so
  `auto` disables them.
- **`scaler.unscale_` runs before clipping.** Clipping scaled gradients makes
  the 1.0 threshold meaningless.
- **Tokenization happens once**, batched, at dataset construction — not per
  `__getitem__`.

Early stopping selects on validation macro F1 and the chosen thresholds are
written into `training.json`, which both `train_cnn` and `evaluate` read. They
did not always: an earlier version silently fell back to 0.5 and reported 0.539
against training's 0.591 for identical weights.

## Evaluation

Two levels, because the task has two levels. Windows are what the model
classifies; contracts are what the question is about.

Document scoring pools chunk probabilities with **noisy-OR** by default —
`P = 1 − Π(1 − pᵢ)` — so two chunks at 0.80 and 0.79 combine to 0.958 instead
of collapsing to 0.80. Neighbouring windows share text, so of any overlapping
windows only the strongest counts. Max-pooling cannot express corroboration at all; the
full comparison of seven rules, the learned aggregator that lost to noisy-OR,
and the auto-selection that overfits are all in [pooling.md](./pooling.md).

Thresholds come from validation and are applied unchanged to test. Correcting a
leak here — document thresholds had been tuned on the split being scored —
moved document F1 from 0.840 to 0.773 while average precision stayed at 0.872,
which is what confirmed the diagnosis rather than a regression.

## Results

Test split: 69 contracts, 3,192 windows, never trained on.

Mean ± standard deviation over seeds.

| Model | Window macro F1 | Window macro AP | Document macro F1 | Document macro AP |
|---|---:|---:|---:|---:|
| TextCNN | 0.642 ± 0.008 | 0.687 ± 0.003 | 0.831 ± 0.009 | 0.899 ± 0.007 |
| BERT | 0.701 ± 0.010 | 0.735 ± 0.014 | 0.870 ± 0.027 | 0.918 ± 0.012 |
| Legal-BERT | 0.726 ± 0.034 | 0.788 ± 0.002 | 0.900 ± 0.020 | 0.947 ± 0.014 |
| Longformer | 0.778† | 0.797† | 0.879 | 0.906 |

BERT and Legal-BERT are seeds 42, 1 and 2 of notebook 3 on a Kaggle T4: 3
epochs, lr 2e-5, batch 16. The CNN is the same three seeds on a Mac. Longformer
is one run of notebook 4 on Kaggle: 10 epochs, batch 1 with 16-step accumulation,
gradient checkpointing. †Its window scores are on 2,600-word windows (313 test
windows against 3,192) and are not comparable with the other rows. Reports for
every run: [classification-reports.md](classification-reports.md).

Per-label window thresholds for the demo's CNN, tuned on validation: Cap on
Liability 0.60 · Non-Compete 0.29 · License Grant 0.71 · Audit Rights 0.70 ·
Termination for Convenience 0.62 · Insurance 0.73. A single 0.5 cut
matches none of them.

**The same command run twice has differed by up to 0.03 macro F1.** Two causes:
the seed was set after the model was built, now fixed, and rounding on the GPU,
which remains. Different seeds can differ by more.

### Status of the two problems

**Problem 1: legal pretraining helps, almost entirely on one label.** Over three
seeds each, Legal-BERT leads BERT by +0.052 window AP and +0.029 document AP, with
no overlap between their runs. The F1 leads (+0.025 and +0.030) are inside the
run-to-run spread, and come from Termination for Convenience; the other five
labels are level. Detail in [handbook chapter 12](../handbook/12-results.md).

**Problem 2: longer context showed no clear benefit.** Longformer scores 0.879
document F1 in one run, inside BERT's range and below every Legal-BERT run. Equal
epochs would have been unfair, since 2,600-word windows leave 1,409 training
windows against 14,106, so it had 10 epochs. Its best was the last one, so it may
not have finished improving.

`legal-risk-train-transformer` now defaults to Legal-BERT, the best model on
these results. It was Longformer, a choice made before either problem was
answered.

Still owed: the evaluation files from notebooks 3 and 4 have been downloaded, but
the model weights are still on Kaggle. Downloading them unblocks
`legal-risk-export-hf` and the two pooling checks that need Longformer's
predictions: noisy-OR against max at ~4 windows, and the learned aggregator.

## Interpretability and delivery

`attribution.py` maps a filter's receptive field back to the phrase that fired
it. It has already earned its place: asked why it flagged Cap on Liability, the
CNN returns the same `product liability insurance` phrases it uses for
Insurance, so it keys on the shared word "liability" rather than on capping
language.

`demo.py` is the Gradio app, `export_web.py` writes the CNN for the browser
demo in `site/demo/`, `export_hf.py` pushes a checkpoint with `id2label` intact.
The published model is `KenX049/cuad-clause-risk-cnn`. The results page and the
browser demo are served from `site/` by GitHub Pages and mirrored to a static
Hugging Face Space.

## Tests

103 checks across nine files, no framework — each runs as a script.

```text
test_data_pipeline.py    13   stdlib only
test_analysis.py          9   stdlib only
test_model_layer.py      19   torch
test_pretrained.py       13   torch, offline
test_pooling.py           8   torch
test_pooling_rules.py    11   the seven rules and their failure modes
test_learned_pooling.py  10   the aggregator and its padding contract
test_interpretability.py 12   torch
test_export_hf.py         8   no network
```

They carry the reasoning, so a decision cannot be quietly reversed: that a CUAD
question is not a category, that a clause must not label windows which do not
contain it, that mean pooling buries a true positive, that max cannot see
corroboration, that noisy-OR saturates on many weak chunks, that short-document
padding must read as absence and not as agreement, and that BERT and Legal-BERT
differ only in checkpoint.
