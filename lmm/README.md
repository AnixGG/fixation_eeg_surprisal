# Five mixed models of fixation-related EEG

All five models use the same 27239 observations from 16 readers. We fit Gaussian linear mixed models by maximum likelihood with crossed random intercepts for reader and original sentence ID (322 IDs). The response is mean EEG in the [250, 450) ms window after fixation onset. Responses to nearby events can overlap in this window, so the estimate cannot be attributed to an isolated N400.

BASE includes surprisal, Zipf frequency, word length and word position. Each single-predictor model adds one eye movement measure to BASE. FULL adds all three. The table gives the surprisal coefficient and its model-based standard error in µV per development SD (6.11032164048621 bits).

| Model | β | SE |
| --- | ---: | ---: |
| BASE | -0.02567 | 0.03494 |
| PREVIOUS_FIXATION | -0.02694 | 0.03494 |
| INCOMING_SACCADE | -0.02414 | 0.03494 |
| CURRENT_FIXATION | -0.02002 | 0.03495 |
| FULL | -0.01954 | 0.03496 |

The [v2.1 protocol](../protocol/README.md) calls for paired participant bootstrap intervals to assess changes in β. These point fits alone cannot establish a negative association or equivalence across models.

## Reproduce the fits

Install the [dependencies](../requirements.txt) and build the [fixation table](../dataset/README.md). From the repository root run

```sh
python -m lmm.fit
python -m lmm.verify
```

The first command calls `load_for_analysis()` and checks row order, grouping and response across the five main designs. It writes two CSVs, optimizer attempts and one array file per model to `lmm/generated/`. For a repeat, pass the same new directory to both commands with `--out lmm/generated_repeat`. The fit command also accepts `--data` for an identical copy of the input CSV. It refuses to overwrite a run and exits with an error if a fit is blocked.

[engine.py](engine.py) fits each model with statsmodels and checks the coefficients and log likelihood against a separate [profile likelihood calculation](crossed.py). All five fits converged with positive reader and sentence variances. In all five runs statsmodels could not return conditional fitted values. The code solved for the random intercepts analytically. The warning in the diagnostics records this fallback.

## Archive comparison

[coefficients.csv](coefficients.csv) and [model_diagnostics.csv](model_diagnostics.csv) contain the five main fits from the 2 November 2026 v2.1 run. The coefficient table keeps the estimates and SEs from `coefficients_all.csv`. The diagnostics include the observation ID digest, likelihood, variance estimates, convergence and profile checks.

The second command compares both tables with these references, checks the stored coefficients, SEs and variances, and verifies the IDs and their order across models. The absolute numerical tolerance is 1e-8 with no relative tolerance.

During preparation we also compared the rerun directly with the original arrays. Observation order, all 31 estimates and SEs, covariance matrices, conditional fitted values and residuals matched exactly. The largest absolute error in the random-intercept equations was below 3e-13.
