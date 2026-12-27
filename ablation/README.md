# Does GPT-2 surprisal improve EEG prediction?

This supplementary experiment followed [H3](../lmm/README.md). Its [plan](plan.json) was fixed on 21 December 2026 before fitting the reduced models. All five H3 models included surprisal. Here we remove only surprisal and refit the remaining coefficients and variance components.

- **FULL**, the primary comparison, retains frequency, word length, position, previous fixation duration, incoming saccade amplitude and current fixation duration.
- **BASE**, the secondary comparison, retains frequency, word length and position.

## Results

Each difference is the score **with surprisal minus the score without it**. A negative change in RMSE or a positive change in R² favors surprisal. Brackets give paired 95% percentile intervals. Pooled scores use all 27239 held-out observations. Macro scores give equal weight to the 16 readers.

| Pair | Scores | ΔRMSE in µV [95% CI] | ΔR² [95% CI] |
| --- | --- | ---: | ---: |
| FULL | Pooled | +0.000145 [-0.000046, +0.000406] | -0.000068 [-0.000194, +0.000022] |
| FULL | Macro | +0.000316 [-0.000078, +0.000820] | -0.000127 [-0.000356, +0.000063] |
| BASE | Pooled | +0.000104 [-0.000137, +0.000429] | -0.000048 [-0.000200, +0.000070] |
| BASE | Macro | +0.000313 [-0.000166, +0.000941] | -0.000114 [-0.000396, +0.000121] |

![Pooled changes in RMSE and R² with paired 95% intervals](ablation.png)

Adding surprisal slightly increased pooled RMSE in both pairs. Within each pair, RMSE fell for 8 readers and rose for 8. All eight intervals include zero. These data do not establish an improvement, a deterioration or equivalence. The comparison concerns prediction of mean fixation-related EEG over [250, 450) ms. It cannot rule out a lexical association or isolate an N400.

[Scores](metrics.csv) · [Paired differences](ablation_differences.csv) · [Reader scores](per_participant.csv) · [FULL by reader](FULL_participant_differences.csv) · [BASE by reader](BASE_participant_differences.csv)

## Reproduce

Run the [H3 commands](../lmm/README.md#reproduce-h3) first. Then run from the repository root

```sh
python -m ablation.fit
python -m ablation.score
python -m ablation.plot
```

[fit.py](fit.py) checks the saved H3 predictions against the fixed coefficients. It checks every retained column in training and test rows, the training ranks and the observation IDs. Each of the 16 folds uses the scales estimated on its 15 training readers. The two reduced models use the same crossed Gaussian ML fit as H3. Prediction sets both reader and sentence random intercepts to zero.

[score.py](score.py) uses the [2000 saved draws](../protocol/bootstrap_draw_plan.json) to resample readers jointly across models. It takes the 2.5th and 97.5th percentiles with linear interpolation and requires at least 1900 successful draws for each interval. Intervals are pointwise and conditional on the fitted models and reading materials. The bootstrap does not retrain the models.

The fit and score commands accept `--data` and `--h3` for alternative input paths. To limit memory, run the fit with `--jobs 1`. All three commands accept the same new `--out` directory. The default `ablation/generated/` stays outside Git. Run `python -m ablation.score --verify-only` to check a completed run without writing files.

## Source and checks

The public plan retains the original model terms, pair order, sign convention and source digests. Its [checksum](plan.sha256) covers the public extract. We verified the original protocol lock, all 84 supplementary inputs and 54 frozen v2.1 files. The historical project-wide check reported missing benchmark test files outside this normal-reading sample. The public preflight passed.

[Reference checks](archived_reference_checks.csv) cover the 32 H3 fits used here. All 32 reduced fits converged with positive variances. One initial optimizer attempt failed. The [fit diagnostics](cv_fit_diagnostics.csv) retain the warnings. The conditional fitted-value fallback concerns training residuals only. [Metric checks](metric_validation.csv) compare weighted resampling with direct duplication of reader rows.

For the public replay, the parameter arrays and optimizer histories for all 32 fits matched the original calculations. We checked 54478 new predictions and 54478 predictions reused from H3. The combined predictions, all scores and differences, and all 2000 rows of bootstrap metrics matched the source files byte for byte. Diagnostics matched after excluding elapsed time. As a separate check, direct duplication of reader rows for every draw reproduced the 48000 scores and differences within 4e-15.
