# Classification reports

One report per training run, on the held-out test contracts, at the
per-label thresholds tuned on validation.

From now on every run writes its own: `legal-risk-evaluate` saves
`classification_report_<split>.txt` next to the run, with a window-level and a
contract-level report, each in scikit-learn's format (per-class precision,
recall, F1 and support, then micro, macro, weighted and samples averages). The
notebooks already call it for every model.

## Kaggle runs, 28 December 2026

Notebooks 3 and 4 run on Kaggle T4s, on the 69-contract test split, with every fix
in [weak-points.md](weak-points.md). These reports are exactly as each run wrote
them, window level then contract level. The executed notebooks, with their
confusion-matrix and metric charts, are saved in [`results/`](../results). The
reports from 15 November, on the old split, are in this file's git history.

### `cnn` (Kaggle, seed 42)

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
textcnn · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.852     0.735     0.789       102
                Non-Compete      0.550     0.386     0.454        57
              License Grant      0.570     0.844     0.681       135
               Audit Rights      0.605     0.802     0.690        86
Termination for Convenience      0.491     0.562     0.524        48
                  Insurance      0.859     0.871     0.865        70

                  micro avg      0.648     0.739     0.690       498
                  macro avg      0.655     0.700     0.667       498
               weighted avg      0.665     0.739     0.689       498
                samples avg      0.112     0.109     0.110       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.894     0.977     0.933        43
                Non-Compete      0.667     0.667     0.667        21
              License Grant      0.951     0.951     0.951        41
               Audit Rights      0.889     0.970     0.928        33
Termination for Convenience      0.618     0.750     0.677        28
                  Insurance      0.903     0.966     0.933        29

                  micro avg      0.838     0.903     0.869       195
                  macro avg      0.820     0.880     0.848       195
               weighted avg      0.842     0.903     0.871       195
                samples avg      0.769     0.805     0.766       195
```

### `bert` (seed 42)

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.798     0.775     0.786       102
                Non-Compete      0.636     0.491     0.554        57
              License Grant      0.821     0.748     0.783       135
               Audit Rights      0.654     0.791     0.716        86
Termination for Convenience      0.560     0.583     0.571        48
                  Insurance      0.812     0.929     0.867        70

                  micro avg      0.738     0.741     0.739       498
                  macro avg      0.714     0.719     0.713       498
               weighted avg      0.740     0.741     0.737       498
                samples avg      0.111     0.109     0.109       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.930     0.930     0.930        43
                Non-Compete      0.818     0.857     0.837        21
              License Grant      0.976     0.976     0.976        41
               Audit Rights      0.914     0.970     0.941        33
Termination for Convenience      0.682     0.536     0.600        28
                  Insurance      0.931     0.931     0.931        29

                  micro avg      0.896     0.882     0.889       195
                  macro avg      0.875     0.867     0.869       195
               weighted avg      0.889     0.882     0.884       195
                samples avg      0.784     0.778     0.765       195
```

### `legal_bert` (seed 42)

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
legal-bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.769     0.814     0.790       102
                Non-Compete      0.508     0.561     0.533        57
              License Grant      0.840     0.778     0.808       135
               Audit Rights      0.608     0.849     0.709        86
Termination for Convenience      0.672     0.854     0.752        48
                  Insurance      0.896     0.857     0.876        70

                  micro avg      0.724     0.791     0.756       498
                  macro avg      0.715     0.786     0.745       498
               weighted avg      0.739     0.791     0.760       498
                samples avg      0.120     0.117     0.118       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.896     1.000     0.945        43
                Non-Compete      0.708     0.810     0.756        21
              License Grant      0.891     1.000     0.943        41
               Audit Rights      0.868     1.000     0.930        33
Termination for Convenience      0.703     0.929     0.800        28
                  Insurance      0.964     0.931     0.947        29

                  micro avg      0.846     0.959     0.899       195
                  macro avg      0.838     0.945     0.887       195
               weighted avg      0.852     0.959     0.901       195
                samples avg      0.775     0.855     0.798       195
```

### `bert_s1`

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.757     0.794     0.775       102
                Non-Compete      0.509     0.509     0.509        57
              License Grant      0.754     0.793     0.773       135
               Audit Rights      0.683     0.826     0.747        86
Termination for Convenience      0.357     0.854     0.503        48
                  Insurance      0.821     0.914     0.865        70

                  micro avg      0.652     0.789     0.714       498
                  macro avg      0.647     0.782     0.695       498
               weighted avg      0.685     0.789     0.726       498
                samples avg      0.120     0.117     0.117       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.955     0.977     0.966        43
                Non-Compete      0.800     0.952     0.870        21
              License Grant      0.952     0.976     0.964        41
               Audit Rights      0.917     1.000     0.957        33
Termination for Convenience      0.531     0.929     0.675        28
                  Insurance      0.906     1.000     0.951        29

                  micro avg      0.833     0.974     0.898       195
                  macro avg      0.843     0.972     0.897       195
               weighted avg      0.863     0.974     0.909       195
                samples avg      0.753     0.862     0.790       195
```

### `legal_bert_s1`

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
legal-bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.728     0.814     0.769       102
                Non-Compete      0.508     0.526     0.517        57
              License Grant      0.872     0.756     0.810       135
               Audit Rights      0.679     0.860     0.759        86
Termination for Convenience      0.771     0.771     0.771        48
                  Insurance      0.845     0.857     0.851        70

                  micro avg      0.745     0.775     0.760       498
                  macro avg      0.734     0.764     0.746       498
               weighted avg      0.754     0.775     0.761       498
                samples avg      0.118     0.115     0.116       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.933     0.977     0.955        43
                Non-Compete      0.850     0.810     0.829        21
              License Grant      1.000     1.000     1.000        41
               Audit Rights      0.943     1.000     0.971        33
Termination for Convenience      0.781     0.893     0.833        28
                  Insurance      0.964     0.931     0.947        29

                  micro avg      0.920     0.949     0.934       195
                  macro avg      0.912     0.935     0.923       195
               weighted avg      0.923     0.949     0.935       195
                samples avg      0.824     0.845     0.824       195
```

### `bert_s2`

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.711     0.794     0.750       102
                Non-Compete      0.579     0.579     0.579        57
              License Grant      0.761     0.800     0.780       135
               Audit Rights      0.626     0.895     0.737        86
Termination for Convenience      0.320     0.812     0.459        48
                  Insurance      0.821     0.914     0.865        70

                  micro avg      0.632     0.807     0.709       498
                  macro avg      0.636     0.799     0.695       498
               weighted avg      0.672     0.807     0.724       498
                samples avg      0.122     0.120     0.120       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.911     0.953     0.932        43
                Non-Compete      0.514     0.905     0.655        21
              License Grant      0.872     1.000     0.932        41
               Audit Rights      0.892     1.000     0.943        33
Termination for Convenience      0.473     0.929     0.627        28
                  Insurance      0.935     1.000     0.967        29

                  micro avg      0.750     0.969     0.846       195
                  macro avg      0.766     0.964     0.842       195
               weighted avg      0.798     0.969     0.865       195
                samples avg      0.686     0.856     0.743       195
```

### `legal_bert_s2`

[`results/3_problem1_legal_bert_kaggle.ipynb`](../results/3_problem1_legal_bert_kaggle.ipynb)

```text
legal-bert · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.487     0.892     0.630       102
                Non-Compete      0.532     0.579     0.555        57
              License Grant      0.665     0.852     0.747       135
               Audit Rights      0.585     0.837     0.689        86
Termination for Convenience      0.587     0.771     0.667        48
                  Insurance      0.771     0.914     0.837        70

                  micro avg      0.596     0.827     0.693       498
                  macro avg      0.605     0.808     0.687       498
               weighted avg      0.607     0.827     0.696       498
                samples avg      0.126     0.122     0.124       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.843     1.000     0.915        43
                Non-Compete      0.818     0.857     0.837        21
              License Grant      0.891     1.000     0.943        41
               Audit Rights      0.868     1.000     0.930        33
Termination for Convenience      0.684     0.929     0.788        28
                  Insurance      0.903     0.966     0.933        29

                  micro avg      0.836     0.969     0.898       195
                  macro avg      0.835     0.959     0.891       195
               weighted avg      0.841     0.969     0.899       195
                samples avg      0.772     0.861     0.798       195
```

### `longformer` (seed 42)

[`results/4_problem2_longformer_kaggle.ipynb`](../results/4_problem2_longformer_kaggle.ipynb)

```text
longformer · test split

Window level (313 windows of 2600 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.810     0.836     0.823        61
                Non-Compete      0.625     0.484     0.545        31
              License Grant      0.897     0.910     0.904        67
               Audit Rights      0.831     0.925     0.875        53
Termination for Convenience      0.452     0.875     0.596        32
                  Insurance      0.950     0.905     0.927        42

                  micro avg      0.766     0.846     0.804       286
                  macro avg      0.761     0.822     0.778       286
               weighted avg      0.795     0.846     0.811       286
                samples avg      0.471     0.493     0.471       286
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      1.000     0.907     0.951        43
                Non-Compete      0.727     0.762     0.744        21
              License Grant      1.000     0.976     0.988        41
               Audit Rights      0.941     0.970     0.955        33
Termination for Convenience      0.542     0.929     0.684        28
                  Insurance      0.933     0.966     0.949        29

                  micro avg      0.850     0.928     0.887       195
                  macro avg      0.857     0.918     0.879       195
               weighted avg      0.885     0.928     0.899       195
                samples avg      0.749     0.817     0.767       195
```

## CNN, three seeds on a Mac, 28 December 2026

The CNN row in the results tables is the mean of these three. Seed 42 is the model in
the browser demo.

### CNN, seed 42

```text
textcnn · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.743     0.794     0.768       102
                Non-Compete      0.375     0.368     0.372        57
              License Grant      0.667     0.830     0.739       135
               Audit Rights      0.624     0.791     0.697        86
Termination for Convenience      0.475     0.583     0.523        48
                  Insurance      0.744     0.871     0.803        70

                  micro avg      0.636     0.745     0.686       498
                  macro avg      0.605     0.706     0.650       498
               weighted avg      0.634     0.745     0.684       498
                samples avg      0.113     0.110     0.111       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.875     0.977     0.923        43
                Non-Compete      0.733     0.524     0.611        21
              License Grant      0.889     0.976     0.930        41
               Audit Rights      0.889     0.970     0.928        33
Termination for Convenience      0.594     0.679     0.633        28
                  Insurance      0.848     0.966     0.903        29

                  micro avg      0.823     0.882     0.851       195
                  macro avg      0.805     0.848     0.821       195
               weighted avg      0.821     0.882     0.847       195
                samples avg      0.740     0.785     0.741       195
```

### CNN, seed 1

```text
textcnn · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.655     0.765     0.706       102
                Non-Compete      0.588     0.175     0.270        57
              License Grant      0.743     0.793     0.767       135
               Audit Rights      0.598     0.814     0.690        86
Termination for Convenience      0.547     0.604     0.574        48
                  Insurance      0.744     0.871     0.803        70

                  micro avg      0.667     0.713     0.689       498
                  macro avg      0.646     0.670     0.635       498
               weighted avg      0.664     0.713     0.671       498
                samples avg      0.108     0.105     0.106       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.976     0.953     0.965        43
                Non-Compete      0.722     0.619     0.667        21
              License Grant      0.911     1.000     0.953        41
               Audit Rights      0.941     0.970     0.955        33
Termination for Convenience      0.667     0.500     0.571        28
                  Insurance      0.875     0.966     0.918        29

                  micro avg      0.880     0.867     0.873       195
                  macro avg      0.849     0.835     0.838       195
               weighted avg      0.870     0.867     0.865       195
                samples avg      0.778     0.764     0.756       195
```

### CNN, seed 2

```text
textcnn · test split

Window level (3192 windows of 300 words, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.784     0.745     0.764       102
                Non-Compete      0.643     0.158     0.254        57
              License Grant      0.686     0.807     0.741       135
               Audit Rights      0.590     0.837     0.692        86
Termination for Convenience      0.581     0.521     0.549        48
                  Insurance      0.816     0.886     0.849        70

                  micro avg      0.691     0.709     0.700       498
                  macro avg      0.683     0.659     0.642       498
               weighted avg      0.693     0.709     0.678       498
                samples avg      0.107     0.105     0.105       498
Samples avg scores each window over its own labels, so the many windows with no
clause count as zero here. Read the per-class rows and the macro average instead.

Contract level (69 contracts, noisy_or pooling, validation-tuned thresholds)

                             precision    recall  f1-score   support

           Cap on Liability      0.932     0.953     0.943        43
                Non-Compete      0.846     0.524     0.647        21
              License Grant      0.891     1.000     0.943        41
               Audit Rights      0.865     0.970     0.914        33
Termination for Convenience      0.621     0.643     0.632        28
                  Insurance      0.900     0.931     0.915        29

                  micro avg      0.854     0.872     0.863       195
                  macro avg      0.842     0.837     0.832       195
               weighted avg      0.853     0.872     0.857       195
                samples avg      0.764     0.764     0.748       195
```

## Runs before reports were automatic

These runs are on the old split with 76 test contracts. Their output folders never left Colab, so their reports are rebuilt from
the per-class precision, recall, F1, average precision and support each notebook
printed. Two consequences:

- **Window level only.** The notebooks printed contract-level macro scores but
  not per-class ones, so contract-level reports are not recoverable.
- **Micro and weighted averages are derived, not printed.** True positives are
  recall × support and predictions are true positives ÷ precision, from values
  rounded to three decimals, so the last digit can be off by one. The samples
  average needs per-window predictions and is omitted. Macro F1 matches each
  run's printed score exactly, which checks the reconstruction.

Longformer's rows are on 2,600-word windows (293 positive labels across 326
test windows) and are not comparable with the 300-word models' rows (514 across
3,314). Compare models at contract level, in the [results](../handbook/12-results.md).

### TextCNN, seed 42

notebook 3, commit `73b6b1b`, `outputs/cnn`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.812     0.750     0.780       104      0.803
                Non-Compete      0.364     0.281     0.317        57      0.285
              License Grant      0.773     0.747     0.760       146      0.840
               Audit Rights      0.607     0.816     0.696        87      0.772
Termination for Convenience      0.528     0.560     0.544        50      0.566
                  Insurance      0.813     0.871     0.841        70      0.861

                  micro avg      0.690     0.706     0.698       514
                  macro avg      0.650     0.671     0.656       514      0.688
               weighted avg      0.689     0.706     0.694       514      0.736
```

### BERT, seed 42

notebook 3, commit `73b6b1b`, `outputs/bert`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.731     0.837     0.780       104      0.842
                Non-Compete      0.651     0.491     0.560        57      0.475
              License Grant      0.687     0.856     0.762       146      0.816
               Audit Rights      0.639     0.874     0.738        87      0.812
Termination for Convenience      0.545     0.720     0.621        50      0.573
                  Insurance      0.896     0.857     0.876        70      0.896

                  micro avg      0.691     0.802     0.742       514
                  macro avg      0.692     0.772     0.723       514      0.736
               weighted avg      0.698     0.802     0.741       514      0.770
```

### Legal-BERT, seed 42

notebook 3, commit `73b6b1b`, `outputs/legal_bert`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.720     0.817     0.766       104      0.868
                Non-Compete      0.551     0.474     0.509        57      0.470
              License Grant      0.680     0.842     0.752       146      0.862
               Audit Rights      0.625     0.862     0.725        87      0.817
Termination for Convenience      0.623     0.760     0.685        50      0.711
                  Insurance      0.871     0.871     0.871        70      0.885

                  micro avg      0.683     0.795     0.735       514
                  macro avg      0.678     0.771     0.718       514      0.769
               weighted avg      0.685     0.795     0.733       514      0.801
```

### BERT, seed 1

notebook 3, commit `73b6b1b`, `outputs/bert_s1`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.731     0.837     0.780       104      0.865
                Non-Compete      0.595     0.386     0.468        57      0.477
              License Grant      0.842     0.801     0.821       146      0.861
               Audit Rights      0.716     0.839     0.772        87      0.759
Termination for Convenience      0.512     0.820     0.631        50      0.668
                  Insurance      0.938     0.871     0.904        70      0.909

                  micro avg      0.740     0.780     0.759       514
                  macro avg      0.722     0.759     0.729       514      0.756
               weighted avg      0.752     0.780     0.758       514      0.790
```

### Longformer, seed 42

notebook 4, first run (3 epochs, undertrained), commit `48977b4`, `outputs/longformer`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.645     0.790     0.710        62      0.768
                Non-Compete      0.280     0.452     0.346        31      0.266
              License Grant      0.656     0.887     0.754        71      0.891
               Audit Rights      0.312     0.722     0.436        54      0.388
Termination for Convenience      0.194     0.212     0.203        33      0.256
                  Insurance      0.943     0.786     0.857        42      0.901

                  micro avg      0.490     0.700     0.577       293
                  macro avg      0.505     0.642     0.551       293      0.578
               weighted avg      0.540     0.700     0.596       293      0.636
```

### Longformer, seed 42

notebook 4, final run (10 epochs), commit `6124e1c`, `outputs/longformer`

```text
                             precision    recall  f1-score   support   avg-prec

           Cap on Liability      0.849     0.726     0.783        62      0.837
                Non-Compete      0.528     0.613     0.567        31      0.564
              License Grant      0.901     0.901     0.901        71      0.926
               Audit Rights      0.758     0.926     0.833        54      0.844
Termination for Convenience      0.263     0.455     0.333        33      0.327
                  Insurance      0.860     0.881     0.871        42      0.901

                  micro avg      0.705     0.785     0.743       293
                  macro avg      0.693     0.750     0.715       293      0.733
               weighted avg      0.746     0.785     0.760       293      0.783
```

