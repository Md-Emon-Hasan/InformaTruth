# Evaluation

Every number quoted in the project README comes from this directory, and each one
is labelled with how it was obtained. Nothing here loads a model.

## Why this directory exists

The fine-tuning run happened in `notebook/Experiment.ipynb` on Colab. It computed
per-sample predictions and wrote a `results.json`, but both went to the Colab path
`/content/liar-roberta` and never reached the repository. What survived was the
notebook's own saved cell output.

That turned out to be enough for most of what matters. A 2x2 confusion matrix and a
threshold sweep carry more information than they appear to, and `derive_metrics.py`
extracts it - exactly, not approximately, for everything except two integrals.

## Files

| File | What it is |
|---|---|
| `results.json` | Aggregates recovered verbatim from the notebook's saved output. Hand-maintained, committed, the single source of truth. |
| `derive_metrics.py` | Computes industry-standard metrics from `results.json`. Pure arithmetic, standard library only. Writes `metrics.json` + `metrics.md`. |
| `make_charts.py` | Regenerates the charts from the same aggregates. |
| `regenerate_predictions.py` | The only script that needs model weights. Produces `predictions.csv` and unlocks the remaining metrics. |
| `regenerate_predictions_colab.ipynb` | The same run as a notebook, for a free Colab or Kaggle GPU. Clones this repo for the weights and the test split, so nothing needs uploading. |
| `metrics.json`, `metrics.md` | Generated. Do not edit by hand. |
| `assets/*.png` | Generated charts. |

```bash
python eval/derive_metrics.py     # metrics.json + metrics.md
python eval/make_charts.py        # assets/*.png
```

## How to read a number in this project

Each value carries one of four provenance labels.

### measured

Computed over all 1283 test rows during the original run and copied here verbatim:
accuracy, macro-F1, precision/recall/F1 per class, ROC AUC, the confusion matrix,
the threshold sweep, per-class accuracy, and the expected calibration error.

### derived (exact)

An exact function of the measured values - no approximation, no model:

| Metric | Value | From |
|---|---|---|
| MCC | 0.2900 | confusion matrix |
| Cohen's kappa | 0.2811 | confusion matrix |
| Balanced accuracy | 0.6511 | confusion matrix |
| Specificity (TNR) | 0.6739 | confusion matrix |
| False positive rate | 0.3261 | confusion matrix |
| Negative predictive value | 0.5032 | confusion matrix |
| Youden's J | 0.3021 | confusion matrix |
| ROC and PR curve points | 19 points | threshold sweep |
| FPR at each recall target | see `metrics.md` | threshold sweep |

The curve reconstruction works because each sweep row reports recall and
flagged_rate, and the class counts are known (823 FAKE, 460 REAL):

```
TP  = recall * 823
FP  = flagged_rate * 1283 - TP
FPR = FP / 460
```

### derived (estimated)

Two values integrate the reconstructed curve over 19 thresholds rather than all
1283 points, so they are close but not exact:

- ROC AUC 0.6928 (the measured 0.6959 is authoritative)
- Average precision ~0.781

Read the AP against its baseline: the test split is 64.15% FAKE, so flagging
everything already scores 0.6415. The lift is about +0.14, not 0.78.

### measured on the committed weights

`predictions.csv` is now present, so these come from the adapter in this
repository rather than from the original run:

| Metric | Value |
|---|---|
| Brier score | 0.2058 |
| ROC AUC (exact) | 0.6984 |
| Average precision (exact) | 0.8037 |
| Macro F1, 95% CI | 0.5658 - 0.6221 (1000 bootstrap rounds) |
| Per-slice macro-F1 | see `metrics.md` |

Note the confidence interval: it does **not** contain the published macro-F1 of
0.6351, which is the same finding the reconciliation below reports.

`predictions.csv` is committed on purpose. It is small, and it makes the whole
evaluation reproducible on a machine with no GPU - `derive_metrics.py` picks it up
automatically on every run.

To regenerate it, use `regenerate_predictions.py` locally, or
`regenerate_predictions_colab.ipynb` on a free Colab or Kaggle GPU (Runtime -> T4
GPU, then Run all; on Kaggle also switch Internet on). The notebook clones this
repository for the adapter and the test split, so nothing needs uploading.

Still unavailable, and not recoverable by inference: **seed variance**, because
the multi-seed run never executed, and the original run's **calibration bin
points**, which were computed but never printed. The reliability curve can be
redrawn from `predictions.csv` for the committed weights, but not for the run
that `results.json` describes.

## The self-checks

A reconstruction is only worth trusting if it reproduces something measured
independently. `derive_metrics.py` runs three checks and exits non-zero if any
fails:

| Check | Result |
|---|---|
| Precision rebuilt from (recall, flagged_rate) vs the reported precision | worst row off by 0.0041 |
| FPR rebuilt at threshold 0.50 vs the confusion matrix's 150/460 | off by 0.0007 |
| ROC AUC integrated over the rebuilt curve vs the measured 0.6959 | off by 0.0031 |

The second is the strongest: the threshold sweep and the confusion matrix were
computed independently in the notebook, and the reconstruction lands on the same
false-positive rate from the sweep alone.

## Provenance: resolved, and the answer matters

This was an open question until `predictions.csv` was generated. It now has an
answer, and `derive_metrics.py` re-checks it on every run.

**The committed adapter ranks statements the same way the measured run did, but
sits on a different probability scale.**

| | predictions.csv | results.json | Delta |
|---|---|---|---|
| ROC AUC | 0.6984 | 0.6959 | +0.0025 |
| Accuracy | 0.6828 | 0.6446 | +0.0382 |
| Macro F1 | 0.5947 | 0.6351 | -0.0404 |

ROC AUC is threshold-free and it agrees, so the model itself carried over. What
moved is the cutoff. The measured run flagged 52.0% of the test split as fake at
a 0.50 threshold; the committed adapter reaches that same share only at **0.68**.
At 0.68 it reproduces the published confusion matrix almost exactly - 306/154/310/513
against the published 310/150/306/517, out of 1283 rows.

So the two sets of numbers are comparable in one direction only:

- **Carries across:** ROC AUC, and anything else computed over the ranking.
- **Does not carry across:** accuracy, macro-F1, precision, recall, the confusion
  matrix, the threshold sweep, the operating-point table. Those describe the
  measured run at its own cutoff.

This has a live consequence. `app/models/classifier.py` picks a label with
`argmax`, which is a 0.50 cutoff - so the served model labels **82.5%** of
LIAR-style statements fake, not the 52.0% the published threshold sweep implies.
The README's threshold table is not a guide to the deployed system's behaviour.

`reconcile()` in `derive_metrics.py` performs this comparison automatically and
prints the verdict whenever `predictions.csv` is present, so the two sources can
never be quietly quoted as one.

## Dataset note

LIAR's six classes are collapsed to two, with `half-true` grouped on the **fake**
side:

| LIAR class | Binary |
|---|---|
| `true`, `mostly-true` | REAL (0) |
| `half-true`, `barely-true`, `false`, `pants-fire` | FAKE (1) |

Every "Precision (Fake)" or "Recall (Fake)" in this project refers to that derived
positive class. The grouping is a judgement call and it moves the numbers: 267
`half-true` statements - 21% of the test split - sit on the fake side, and they are
the class the model handles worst (0.532 accuracy, mean P(Fake) 0.534, essentially
on the decision boundary).
