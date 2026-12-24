# Statistical protocol v2.1

The analysis plan was amended on 2 November 2026 after preliminary results had been reviewed and before the main H1–H3 fits. The amendment retained the EEG definition and replaced the earlier development/holdout comparison with an analysis of all 16 readers. It was not an initial preregistration.

[plan.json](plan.json) is a public extract of the amended plan. It records the model terms, estimation settings, contrasts, uncertainty and prediction rules. Local paths and references to private scripts were removed. The [main LMM stage](../lmm/README.md) uses these inputs for point estimates. Bootstrap draws and held-out predictions are outside this release.

## Run the input checks

Build the [fixation table](../dataset/README.md) first. From the repository root run

```sh
python protocol/preflight.py
```

Use `--data` for a copy of the same CSV elsewhere. The script checks the input files against [checksums.json](checksums.json) and the cohort digest in [dataset/summary.json](../dataset/summary.json). It stops on a mismatch. It writes no files.

`load_for_analysis()` returns a dictionary keyed by design name. Each value contains a pandas DataFrame in CSV row order and a NumPy matrix with the intercept first. The response is the unscaled `scalp90_uv` field, called `scalp90_HP0.1` in the archive. It measures fixation-related EEG over [250, 450) ms. Overlapping responses limit its interpretation as an isolated component.

## Predictors and comparisons

The five main Gaussian mixed models share 27239 observations and crossed random intercepts for reader and original sentence ID. The 322 IDs represent 317 distinct texts. BASE includes surprisal, Zipf frequency, word length and position. The other models add previous fixation duration, incoming saccade amplitude and current fixation duration individually or together.

[main_scales.json](main_scales.json) preserves the original development means and population SDs for the lexical terms. One surprisal SD equals 6.11032164048621 bits. The eye movement terms use log1p followed by standardization over the fixed cohort. Durations enter in seconds and saccade amplitude in degrees. All SDs use ddof 0.

- H1 reports the surprisal coefficient and the signed change from BASE in µV per SD. Paired 95% percentile intervals use 2000 participant bootstrap draws with seed 20261101 and at least 1900 joint successes per estimand. A small or uncertain change does not establish equivalence.
- H2 compares signed changes in the surprisal coefficient pairwise using the same bootstrap draws. Absolute changes are ranked descriptively.
- H3 holds out each participant once and predicts from fixed effects only. Each fold estimates its own scales from the 15 training participants. **Do not use the matrices returned here as CV inputs.**
- The duration check adds a flag for current duration ≥ 0.45 s and its interaction with standardized surprisal to BASE. The previous-word comparison uses identical rows for both designs, excluding 826 sentence-initial words. Its extra terms use the archived development scales for rows with a previous word.

## Reproduction

The code follows the archived v2.1 input contract. [Reference checks](design_preflight.json) include IDs, dimensions, ranks and condition numbers. All eight fixed-effect matrices had full column rank. The five main designs and duration interaction use 27239 rows. The two previous-word designs use 26413.

During preparation we compared every matrix and response with the original implementation on its archived cohort. The observation order matched and the maximum absolute difference was zero. The public preflight checks condition numbers with an absolute tolerance of 1e-12 for numerical roundoff. No models are fitted at this stage.
