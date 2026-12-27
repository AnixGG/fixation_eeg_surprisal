# Does GPT-2 surprisal improve EEG prediction?

All five models in [H3](../lmm/README.md) included surprisal. To see what it added, we removed just that predictor and fitted each model again. We set the [comparison plan](plan.json) on 21 December 2026 before fitting these reduced models.

We focused on FULL, which keeps word frequency, length, position and all three eye movement measures. We also tested BASE, which keeps only frequency, length and position.

## Results

For both models, adding surprisal reduced prediction error for eight readers and increased it for eight. Pooled error rose slightly. All eight intervals included zero, so these results leave both a gain and a loss in predictive accuracy plausible.

We subtracted each score without surprisal from the score with surprisal. Lower RMSE and higher R² favour surprisal. Pooled scores give each of the 27239 fixations equal weight. Macro averages give each of the 16 readers equal weight.

| Pair | Scores | ΔRMSE in µV [95% CI] | ΔR² [95% CI] |
| --- | --- | ---: | ---: |
| FULL | Pooled | +0.000145 [-0.000046, +0.000406] | -0.000068 [-0.000194, +0.000022] |
| FULL | Macro | +0.000316 [-0.000078, +0.000820] | -0.000127 [-0.000356, +0.000063] |
| BASE | Pooled | +0.000104 [-0.000137, +0.000429] | -0.000048 [-0.000200, +0.000070] |
| BASE | Macro | +0.000313 [-0.000166, +0.000941] | -0.000114 [-0.000396, +0.000121] |

![Changes in pooled prediction error and R² after adding surprisal](ablation.png)

The [scores](metrics.csv) and [paired differences](ablation_differences.csv) summarise the [reader results](per_participant.csv). You can also see the change for each reader in [FULL](FULL_participant_differences.csv) and [BASE](BASE_participant_differences.csv).

This comparison concerns prediction of mean EEG amplitude from 250 to 450 ms after fixation onset. It cannot rule out an association with surprisal or identify an isolated N400.

## Repeat the comparison

Run [H3](../lmm/README.md#reproduce-h3) first. Then run these commands from the repository root.

```sh
python -m ablation.fit
python -m ablation.score
python -m ablation.plot
```

The [fitting code](fit.py) checks the saved H3 predictions, reader splits, observation IDs, training ranks and retained predictor columns. Each fold uses scales from its 15 training readers. We refit the coefficients and variance components by maximum likelihood. Predictions set both reader and sentence random intercepts to zero.

The [scoring code](score.py) resamples the same readers for both models using [2000 draws](../protocol/bootstrap_draw_plan.json). We use the 2.5th and 97.5th percentiles with linear interpolation and require at least 1900 successful draws per interval. We reuse the predictions, so each interval is conditional on the fitted models and reading materials.

The first two commands accept `--data` and `--h3` for other input paths. Use `--jobs 1` to limit memory. For another run, give all three commands the same new `--out` directory. The default is `ablation/generated/`. To check saved results, run `python -m ablation.score --verify-only`.

## What we verified

We checked the [plan checksum](plan.sha256) and the [32 original H3 fits](archived_reference_checks.csv). All 32 reduced models converged with positive variances. One needed a second optimizer attempt. The [diagnostics](cv_fit_diagnostics.csv) include warnings about calculating fitted values for training residuals.

The fitted arrays and optimizer histories matched the original calculations. We checked 54478 new predictions and 54478 reused from H3. The combined predictions, scores, differences and 2000 rows of bootstrap metrics matched byte for byte. We also [repeated the scoring](metric_validation.csv) with explicit copies of reader rows for every draw. All 48000 scores and differences agreed within 4e-15.
