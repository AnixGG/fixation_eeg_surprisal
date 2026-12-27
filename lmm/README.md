# Surprisal, eye movements and EEG

We fitted five models to the same 27239 fixations from 16 readers. Each model estimates how much mean EEG amplitude changes when surprisal increases by one standard deviation (6.11 bits). The EEG window starts 250 ms after fixation onset and ends just before 450 ms. Nearby fixations can contribute to the signal.

BASE accounts for word frequency, length and position alongside surprisal. Three models add one eye movement measure each. FULL includes all three. Following the [analysis plan](../protocol/README.md), we fitted Gaussian mixed models by maximum likelihood with random intercepts for reader and sentence ID.

## H1. How does the surprisal estimate change after adjustment?

All five estimates were negative, but every coefficient interval included zero. With only 16 independent readers we cannot establish the direction of the association.

The table gives estimates in µV per SD of surprisal. The change is the adjusted estimate minus BASE. Brackets show 95% confidence intervals from resampling readers.

| Model | β [95% CI] | Change from BASE [95% CI] |
| --- | ---: | ---: |
| BASE | -0.02567 [-0.08201, +0.05638] | - |
| PREVIOUS_FIXATION | -0.02694 [-0.08320, +0.05505] | -0.00127 [-0.00386, +0.00022] |
| INCOMING_SACCADE | -0.02414 [-0.08117, +0.05577] | +0.00152 [-0.00186, +0.00298] |
| CURRENT_FIXATION | -0.02002 [-0.07798, +0.06285] | +0.00565 [+0.00042, +0.01474] |
| FULL | -0.01954 [-0.07828, +0.06266] | +0.00613 [-0.00153, +0.01560] |

Adding current fixation duration alone moved the estimate towards zero. The interval for that shift excluded zero. With all three measures together, the interval for the shift included zero. This leaves room for changes in either direction and does not establish equivalence.

![Surprisal coefficients and changes from BASE](H1_intervals.png)

The [H1 table](H1.csv) also gives model-based standard errors and Wald intervals. We use paired bootstrap intervals for the changes.

## H2. Do the three adjustments shift the estimate differently?

Current fixation duration gave the [largest absolute shift](H2_descriptive_absolute_shift_rank.csv). Previous fixation duration moved the estimate in the opposite direction.

| Adjustment pair | Difference | Pointwise 95% CI |
| --- | ---: | ---: |
| Previous duration − saccade amplitude | -0.00280 | [-0.00507, +0.00074] |
| Previous duration − current duration | -0.00692 | [-0.01595, -0.00083] |
| Saccade amplitude − current duration | -0.00412 | [-0.01349, +0.00066] |

For each [pair](H2.csv), we subtract the second signed shift from the first in µV per SD. Since both shifts use BASE, [the calculation](h2.py) reduces to subtracting the adjusted coefficients within each draw. All three comparisons used 2000 paired draws.

![Differences between signed shifts for pairs of eye movement measures](H2_intervals.png)

Only the interval for previous minus current duration excluded zero. Each interval covers one signed comparison. They do not establish which adjustment has the largest absolute effect.

## H3. Do eye movement predictors improve prediction for a new reader?

We left out one reader at a time and fitted each model on the other 15. Every fixation received one prediction per model. The table pools all held-out predictions. A lower root mean squared error (RMSE) or a higher R² means better prediction.

| Model | RMSE (µV) | R² |
| --- | ---: | ---: |
| BASE | 4.313124 | -0.005386 |
| PREVIOUS_FIXATION | 4.313309 | -0.005472 |
| INCOMING_SACCADE | 4.312493 | -0.005091 |
| CURRENT_FIXATION | 4.312611 | -0.005147 |
| FULL | 4.311915 | -0.004822 |

FULL reduced RMSE for 9 of 16 readers. Pooled RMSE changed by -0.001209 µV compared with BASE (95% interval -0.004934 to +0.002393). The change in R² was +0.000564 (-0.001173 to +0.002305). Both intervals include zero. All five models had higher squared error than a constant prediction equal to the pooled observed mean.

![Changes in pooled RMSE and R² compared with BASE](H3_intervals.png)

Giving [each reader](H3_per_participant.csv) equal weight led to a mean change of -0.000239 µV in RMSE and -0.000169 in R². The [paired intervals](H3_differences.csv) include zero for both [averages](H3_metrics.csv). We found no clear gain for new readers.

The [training code](cv.py) estimates all seven scales from training rows alone. Predictions use only fixed effects. For 27217 of 27239 test observations, the sentence ID also appeared in training. This limits what we can say about new sentences. All five models include surprisal. We [tested its contribution separately](../ablation/README.md).

The [scoring code](metrics.py) resamples readers using the same 2000 draws for all models. It reuses their predictions, so the intervals are conditional on the fitted models. We [checked the scores](H3_metric_engine_validation.csv) by duplicating reader rows directly on draws 0, 1 and 1999 for all five models.

## Reproduce H1 and H2

Install the [dependencies](../requirements.txt) and build the [fixation table](../dataset/README.md). Run from the repository root with fresh output directories.

```sh
python -m lmm.fit
python -m lmm.bootstrap
python -m lmm.h1
python -m lmm.h2
```

The first command checks the inputs and saves the five fits in `lmm/generated/`. The next two use the [same reader draws](../protocol/bootstrap_draw_plan.json) and write refits and intervals to `lmm/generated_h1/`. H2 reuses these fits and writes comparisons to `lmm/generated_h2/`. The bootstrap uses three workers by default. Use `--jobs 1` to reduce memory use.

For another run, choose a new `--out` for `lmm.fit` and pass it as `--points` to the other three commands. Give `lmm.bootstrap` and `lmm.h1` the same new `--out`. Pass that directory to `lmm.h2` as `--bootstrap` and choose a separate `--out` for H2. All four commands accept `--data` for another copy of the input CSV.

## Reproduce H3

H3 needs only the same fixation table. You can run it independently of H1 and H2.

```sh
python -m lmm.cv
python -m lmm.h3
```

The first command saves the 80 fits, training IDs, optimizer attempts and predictions in `lmm/generated_h3/`. The second checks the splits, reconstructs the predictions and calculates the scores and intervals. Both accept `--data` and the same new `--out` for a repeat. Use `--jobs 1` on the first command to reduce memory use.

## How we checked the fits

The [fitting code](engine.py) checks statsmodels estimates and log likelihoods against a separate [profile likelihood calculation](crossed.py). All five models converged with positive reader and sentence variances. In each fit statsmodels could not return conditional fitted values. We solved for the random intercepts analytically. The [diagnostics](model_diagnostics.csv) record this warning. The largest error in the equations was below 3e-13.

For each [bootstrap draw](bootstrap.py), repeated copies of a reader have separate random intercepts. Sentence IDs stay shared and predictor scales stay fixed. We re-estimate all coefficients and variances. We [checked this calculation](bootstrap_engine_validation.csv) against explicit copies of the rows for all models on draw 0 and for BASE and FULL on draw 1999.

The [interval code](h1.py) takes the 2.5th and 97.5th percentiles with linear interpolation. We calculate each difference within a draw first. Fewer than 1900 successful draws for a coefficient or a pair give a `BLOCKED` result. The [bootstrap summary](bootstrap_summary.csv) lists warnings, failures and estimates on the boundary.

We compared our results with the original calculations from 2 November 2026.

- H1 matched the observation order, [31 estimates](coefficients.csv), standard errors, covariance matrices, fitted values and residuals. All 10000 refits succeeded. Their estimates, diagnostics and flags agreed after excluding elapsed time.
- H2 reproduced all 6000 paired differences exactly. Both result tables matched the original files byte for byte.
- H3 converged in all 80 fits. In 17 cases the first L-BFGS attempt failed and Powell succeeded. The [fold diagnostics](H3_fit_diagnostics.csv) record these attempts. The warning about conditional fitted values affects training residuals only. Changing held-out EEG and surprisal values on a copy left the training rows and scales unchanged in all 16 folds.

## Check a completed run

Run these commands after H1 to H3 and the [additional checks](../auxiliary/README.md).

```sh
python -m lmm.quality_check
python -m lmm.plot
```

The [first command](quality_check.py) rebuilds the eight designs and checks the [ordered inputs](quality_checks.json), reader draws, fitted values, refits, intervals and predictions. It verifies that the inputs, code and saved results stayed unchanged during the check. It fits no new models.

To check one result, run `python -m lmm.h1 --verify-only`, `python -m lmm.h2 --verify-only` or `python -m lmm.h3 --verify-only`.

The [second command](plot.py) checks the three interval tables against the published CSVs and saves the plots to a new `lmm/generated_plots/` directory. For another copy use `--out lmm/generated_plots_repeat`.

## Compare two runs

Use a second checkout of the same version with an identical fixation table. Fit the main and supplementary models there from scratch. From the first checkout, pass the path to the second one.

```sh
python -m lmm.reproduce_compare ../zuco2-repeat
```

The [comparison](reproduce_compare.py) checks both runs and rejects shared fit files. Both verification commands print their results. Use `--save` with a new JSON filename to keep a copy. The absolute tolerance of 1e-8 with zero relative tolerance allows for rounding. It says nothing about statistical precision.

Our [repeat run](reproducibility.json) matched all 88 sets of fitted arrays, 16000 bootstrap records, 136195 predictions and seven result tables exactly. The 88 fits comprise eight models on the full or restricted sample and 80 fits for held-out readers. The separate surprisal test has its own check, `python -m ablation.score --verify-only`.
