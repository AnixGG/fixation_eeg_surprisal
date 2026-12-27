# Analysis plan

We updated the plan on 2 November 2026 after reviewing preliminary results and before fitting the main models. We kept the EEG measure and decided to use all 16 readers together. The original development and holdout groups no longer serve as a separate test. This revision should not be read as a preregistration.

The [plan](plan.json) lists the predictors, model settings and comparisons. The [results](../lmm/README.md) are separate so you can check the inputs before fitting anything.

## What stays the same across models?

All five main models use the same 27239 fixations. The outcome is mean EEG amplitude in µV from 250 ms up to 450 ms after fixation onset, excluding the endpoint. We fit Gaussian mixed models with random intercepts for reader and sentence ID. We keep all 322 IDs even though they represent 317 distinct texts.

BASE includes surprisal, Zipf frequency, word length and word position. We then add three measures one at a time and together in FULL.

- How long did the previous physical fixation last?
- How far did the eyes move to reach this fixation?
- How long did the current fixation last?

For the coefficient comparisons we use the [original means and standard deviations](main_scales.json) from the development sample for word predictors. One SD of surprisal is 6.11032164048621 bits. We apply `log1p` to durations in seconds and saccade amplitude in degrees, then standardise them across the fixed sample. All standard deviations use `ddof=0`.

## What do we compare?

1. H1 estimates the surprisal coefficient in µV per SD. We subtract the BASE coefficient from each adjusted coefficient on the same rows.
2. H2 compares the three individual adjustments in pairs. We use signed differences for the intervals and absolute shifts only to describe the ranking.
3. H3 asks how well the models predict EEG for a new reader. We [leave each reader out once](cv_participant_folds.csv), estimate all seven scales on the other 15 readers and use only fixed effects for prediction. The [fold checks](cv_plan.json) verify training and test IDs and training scales.

The [additional checks](../auxiliary/README.md) split fixations at 450 ms and test an interaction with surprisal. A separate comparison adds predictors for the preceding word. Both models in that comparison exclude the same 826 sentence beginnings and use the original scales for the preceding word.

## How we estimate uncertainty

Each of the [2000 draws](bootstrap_draw_plan.json) samples 16 readers with replacement. We use the same readers for both sides of each comparison. H1 and H2 refit the models. H3 resamples the predictions already made for held-out readers.

We take the 2.5th and 97.5th percentiles for each interval. A comparison needs at least 1900 successful paired draws. The code checks the saved draws against their checksum and regenerates the sequence with PCG64 and seed 20261101.

## Check the inputs

Build the [fixation table](../dataset/README.md), then run the following command from the repository root.

```sh
python protocol/preflight.py
```

The script checks [file hashes](checksums.json), the [table checksum](../dataset/summary.json) and the [eight model designs](design_preflight.json). It stops on a mismatch. It writes no files and fits no models. Use `--data` if you keep the same CSV elsewhere.

`load_for_analysis()` returns the rows in CSV order and a matrix with the intercept first for each design. The response is the unscaled `scalp90_uv` column. For cross-validation, use the [H3 commands](../lmm/README.md#reproduce-h3) so each fold learns its own scales.

All eight matrices had full column rank. Six used 27239 rows and two used 26413. Row order, matrix values and responses matched the original calculation exactly. We allow an absolute difference of 1e-12 in condition numbers for rounding.
