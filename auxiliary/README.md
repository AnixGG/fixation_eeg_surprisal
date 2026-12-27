# Fixation duration and the previous word

We used the [same scales](../protocol/README.md) and [mixed models](../lmm/README.md) to ask two further questions. Does the association with surprisal differ for longer fixations? Does it change when we account for the word immediately before the current one?

## Short and long fixations

We added a duration indicator and its interaction with surprisal to BASE. A fixation counted as long if it lasted at least 450 ms. Seven fell exactly on the boundary. We had 26070 short fixations and only [1169 long ones](duration_group_counts.csv). Long fixations came from 15 readers. YFS had none.

The estimates for short and long fixations had opposite signs. The interval for their difference was wide and included zero. We cannot tell which group has the more negative association.

## The previous word

We can only add the previous word to the model if the current word has one. We first removed the 826 observations at the start of a sentence and fitted BASE again. Its coefficient changed from -0.025668 to -0.061862 µV per SD.

We then added the preceding word's surprisal, frequency and length on the same 26413 rows from all 16 readers. We [looked up that word](../dataset/README.md) even when the reader skipped it. The estimate became -0.061674 µV per SD. Most of the observed shift came from changing the sample. The small further change leaves some uncertainty in both directions.

## Estimates

Values are in µV per standard deviation of current word surprisal (6.11 bits). Each row has its own 95% bootstrap interval.

| [Contrast](auxiliary_contrasts.csv) | Estimate | 95% interval |
| --- | ---: | ---: |
| Short fixation slope | −0.029972 | [−0.083707, +0.051412] |
| Long minus short slope | +0.091821 | [−0.056954, +0.233995] |
| Long fixation slope | +0.061849 | [−0.099644, +0.239494] |
| Restrict BASE to words with a predecessor | −0.036194 | [−0.064287, −0.015725] |
| Add previous-word predictors on the restricted rows | +0.000188 | [−0.003474, +0.003930] |

The slope for long fixations is the sum of the short fixation slope and the interaction. The secondary Wald interval uses their covariance. The [coefficient table](coefficients_all.csv) includes Wald intervals. For differences between models we use only paired bootstrap intervals.

## What remains in the residuals?

Even after accounting for reader and sentence, nearby observations had [correlated residuals](residual_serial_dependence.csv). Across 90 recordings the median correlation between successive retained observations was 0.399 for both BASE and FULL. We ordered observations by [fixation onset within each run](residual_lag1.png). Other physical fixations can fall between them.

Both [residual distributions](residual_distribution.csv) had heavy tails, with excess kurtosis around 10.5. The plots for [BASE](diagnostics_BASE.png) and [FULL](diagnostics_FULL.png) show normal quantiles and residuals against fitted values. The EEG windows may still contain responses to nearby events.

## Repeat the checks

Run `python -m lmm.fit` and `python -m lmm.bootstrap` first. The comparison of samples reuses the saved BASE fits.

```sh
python -m auxiliary.fit
python -m auxiliary.score
python -m auxiliary.plot
```

The commands write to `auxiliary/generated/`. For a repeat, pass the same new `--out` to all three. To check existing results without writing files, run `python -m auxiliary.score --verify-only`. The absolute tolerance for rounding is 1e-8.

All three [additional models](model_diagnostics.csv) converged. The warnings record where we calculated random intercepts directly because statsmodels could not return fitted values. An independent calculation agreed within 6e-15 µV across all eight models.

All [6000 refits](bootstrap_summary.csv) succeeded using the same 2000 reader draws as H1. On [draw 0](bootstrap_engine_validation.csv) we also repeated the calculation with explicit copies of each reader's rows. We calculated paired differences before taking percentiles and required at least 1900 successful pairs.

The ordered inputs, fitted arrays and refit records matched both original runs after excluding elapsed time. The contrasts, residual tables and three plots matched byte for byte. We also recovered the same group counts from the duration indicator and reader IDs.
