# Five mixed models of fixation-related EEG

All five models use the same 27239 observations from 16 readers. We fit Gaussian linear mixed models by maximum likelihood with crossed random intercepts for reader and original sentence ID (322 IDs). The response is mean EEG in the [250, 450) ms window after fixation onset. Responses to nearby events can overlap in this window, so the estimate cannot be attributed to an isolated N400.

BASE includes surprisal, Zipf frequency, word length and word position. Each single-predictor model adds one eye movement measure to BASE. FULL adds all three. One development SD of surprisal is 6.11032164048621 bits.

## H1. How does the surprisal estimate change after adjustment?

Both columns are in µV per SD. Brackets give pointwise 95% participant bootstrap intervals. Each change is the adjusted coefficient minus BASE.

| Model | β [95% CI] | Change from BASE [95% CI] |
| --- | ---: | ---: |
| BASE | -0.02567 [-0.08201, +0.05638] | — |
| PREVIOUS_FIXATION | -0.02694 [-0.08320, +0.05505] | -0.00127 [-0.00386, +0.00022] |
| INCOMING_SACCADE | -0.02414 [-0.08117, +0.05577] | +0.00152 [-0.00186, +0.00298] |
| CURRENT_FIXATION | -0.02002 [-0.07798, +0.06285] | +0.00565 [+0.00042, +0.01474] |
| FULL | -0.01954 [-0.07828, +0.06266] | +0.00613 [-0.00153, +0.01560] |

All five coefficient intervals include zero. Adding current fixation duration alone shifted the estimate towards zero and its paired interval excludes zero. The interval for the joint adjustment includes zero. These data leave the direction of the association uncertain and do not establish equivalence. There are only 16 independent readers.

[H1.csv](H1.csv) also gives the model-based SEs and secondary Wald intervals for the five coefficients. For a change we subtract coefficients within each draw before taking the percentiles.

## H2. Do the three adjustments shift the estimate differently?

Each [comparison](H2.csv) subtracts the second signed shift from the first in µV per SD. BASE cancels, so [h2.py](h2.py) subtracts the two adjusted coefficients within each draw. A draw counts when both models in the pair succeeded. All three comparisons used 2000 draws.

| Adjustment pair | Difference | Pointwise 95% CI |
| --- | ---: | ---: |
| Previous duration − saccade amplitude | -0.00280 | [-0.00507, +0.00074] |
| Previous duration − current duration | -0.00692 | [-0.01595, -0.00083] |
| Saccade amplitude − current duration | -0.00412 | [-0.01349, +0.00066] |

Current fixation duration had the [largest absolute point shift](H2_descriptive_absolute_shift_rank.csv). Previous duration moved the estimate in the opposite direction. Only the interval for previous minus current duration excluded zero. These intervals address signed differences and give no simultaneous coverage guarantee. The ranking by magnitude is descriptive.

## H3. Do eye movement predictors improve prediction for a new reader?

We held out each of the 16 readers once. For every model, each of the 27239 fixations received one prediction from a fit on the other 15 readers. The table pools all held-out observations.

| Model | RMSE (µV) | R² |
| --- | ---: | ---: |
| BASE | 4.313124 | -0.005386 |
| PREVIOUS_FIXATION | 4.313309 | -0.005472 |
| INCOMING_SACCADE | 4.312493 | -0.005091 |
| CURRENT_FIXATION | 4.312611 | -0.005147 |
| FULL | 4.311915 | -0.004822 |

FULL reduced RMSE for 9 of 16 readers. Across all observations, FULL minus BASE was −0.001209 µV for RMSE (95% interval −0.004934 to +0.002393) and +0.000564 for R² (−0.001173 to +0.002305). Both intervals include zero. All five pooled R² values were negative, so each model had a larger squared error than the reference based on the pooled observed mean.

When each reader gets equal weight, the mean RMSE change is −0.000239 µV and the mean R² change is −0.000169. The [paired intervals](H3_differences.csv) also include zero for these averages. See the [pooled and macro scores](H3_metrics.csv) and [individual scores](H3_per_participant.csv).

[cv.py](cv.py) fits each model on the training readers after estimating all seven predictor scales on their rows. It predicts from the fixed effects alone, even for sentences seen in training. In 27217 of 27239 test observations the sentence ID occurred in training. This design addresses new readers on largely shared materials. BASE and FULL both include surprisal.

[metrics.py](metrics.py) uses the same 2000 participant draws for all models. Each draw resamples the saved predictions, with no refitting. The intervals are conditional on the fitted models. We checked the weighted calculations against direct duplication of reader rows on draws 0, 1 and 1999 for all five models. [Numerical checks](H3_metric_engine_validation.csv)

## Reproduce H1 and H2

Install the [dependencies](../requirements.txt) and build the [fixation table](../dataset/README.md). Run from the repository root in a fresh checkout.

```sh
python -m lmm.fit
python -m lmm.bootstrap
python -m lmm.h1
python -m lmm.h2
```

- `lmm.fit` checks the [v2.1 inputs](../protocol/README.md) and writes the point fits to `lmm/generated/`. Older runs need a fresh fit to save the profile variance ratios used to start the bootstrap.
- `lmm.bootstrap` checks the point fits and the [draw plan](../protocol/bootstrap_draw_plan.json). It writes engine checks and one record per fit to `lmm/generated_h1/`. The default is three workers. Use `--jobs 1` to run one model at a time.
- `lmm.h1` writes the intervals and diagnostics there and compares them with the archived tables. To check a completed run without writing files or refitting models, run `python -m lmm.h1 --verify-only`.
- `lmm.h2` reuses the saved point fits and bootstrap records. It writes the comparisons and ranking to `lmm/generated_h2/`. Run `python -m lmm.h2 --verify-only` to check them again.

For a repeat, set a new `--out` for `lmm.fit` and pass it as `--points` to each later command. Use the same new `--out` for `lmm.bootstrap` and `lmm.h1`. Pass that directory to `lmm.h2` as `--bootstrap` and choose a separate `--out` for H2. All four commands accept `--data` for an identical copy of the input CSV.

## Reproduce H3

Start from the same fixation table. H3 runs independently of the H1 and H2 outputs.

```sh
python -m lmm.cv
python -m lmm.h3
```

The first command fits the 80 models and writes the training IDs, model arrays, optimizer attempts, diagnostics and held-out predictions to `lmm/generated_h3/`. Use `--jobs 1` to limit memory use. For a repeat, pass the same new `--out` directory to both commands. Both accept `--data` for a copy of the input CSV.

The second command checks the splits, reconstructs the fixed-effect predictions and computes scores and intervals. Run `python -m lmm.h3 --verify-only` to repeat these checks without changing the saved files. Predictions and the table of bootstrap scores stay local.

## How the H1 and H2 refits work

[engine.py](engine.py) fits each model with statsmodels and checks the coefficients and log likelihood against a separate [profile likelihood calculation](crossed.py). All five fits converged with positive reader and sentence variances. In all five runs statsmodels could not return conditional fitted values. The code solved for the random intercepts analytically. The warning in the diagnostics records this fallback.

[bootstrap.py](bootstrap.py) uses the same draw for all five models. Each copy of a reader has a separate row in the reader-by-sentence counts. Sentence IDs stay shared and the predictor scales stay fixed. Each refit estimates the fixed effects, both random intercept variances and the residual variance. We checked this calculation against explicit copies of the observations for all five models on draw 0 and for BASE and FULL on draw 1999. [Engine checks](bootstrap_engine_validation.csv)

[h1.py](h1.py) takes the 2.5th and 97.5th percentiles with linear interpolation. Failed fits retain their draw numbers. A coefficient needs 1900 successful fits and a change needs 1900 draws where both models succeeded. An interval below that threshold is marked `BLOCKED`. The [bootstrap summary](bootstrap_summary.csv) reports failures, warnings and boundary estimates.

## Archive comparison

The reference tables come from the v2.1 run of 2 November 2026. [Coefficients](coefficients.csv) and [diagnostics](model_diagnostics.csv) cover the five main models. The public checks use an absolute tolerance of 1e-8 for numerical roundoff and no relative tolerance. The large per-draw table stays local.

During preparation we compared observation order, all 31 estimates and SEs, covariance matrices, conditional fitted values and residuals with the original arrays. They matched exactly. The largest absolute error in the random-intercept equations was below 3e-13.

All 10000 refits succeeded. We compared them by draw and model with the five main models in the original run. Coefficient vectors, variance components, likelihoods, gradients, sample sizes, optimizer messages and flags agreed exactly. We excluded elapsed time. The nine rows of [H1.csv](H1.csv) matched the original file byte for byte.

For H2 we checked all 6000 paired differences against the archived refits. They matched exactly. Both H2 tables matched the original run and its independent repeat byte for byte.

For H3 all 80 fits converged. The first L-BFGS attempt failed in 17 fits. The prescribed Powell fallback and profile check succeeded. The [fold diagnostics](H3_fit_diagnostics.csv) preserve the warnings and final estimates. The warning about conditional fitted values concerns the training residuals. Held-out predictions use only the fixed coefficients.

All 136195 predictions, scores, paired intervals and 2000 rows of bootstrap metrics matched both archived runs byte for byte. All 80 sets of fit arrays matched the original run exactly. We compared the full diagnostics except for elapsed time. Changing the held-out EEG and surprisal values on a copy left the training rows and scales unchanged in all 16 folds.
