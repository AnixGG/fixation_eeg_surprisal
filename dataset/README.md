# Fixation-level dataset

One row represents the first saved fixation on a word that passed EEG quality control during normal reading. The retained cohort defines the rows. Joining the tables does not remove any observations.

## Reproduce

Run these commands from the repository root after [alignment](../audit/alignment/README.md), [EEG preprocessing](../eeg/README.md) and [word scoring](../language/README.md). Use the versions in the root requirements file.

```sh
python dataset/build_dataset.py
python dataset/verify_dataset.py
```

The builder reads `eeg/generated/cohort.csv`, `audit/alignment/full_generated/matched_fixations.csv` and `language/generated/word_predictors.csv`. Use `--cohort`, `--matches` and `--words` for alternative file locations. Both commands accept `--out`. The builder requires a new directory and writes `analysis_dataset.csv` there. The default directory is `dataset/generated/` and is ignored by Git.

## Row definitions

- The EEG observation ID is the MATLAB fixation ID. The event join also checks participant, run, sentence and word IDs. The NEMAR fixation ID points to the physical event. The word join uses participant, sentence and word IDs.
- `scalp90_uv` is mean fixation-related EEG in µV over the ROI from 250 ms up to but excluding 450 ms. Neighbouring responses can overlap this window.
- Onsets, durations and the interval to the next physical fixation are in seconds. Incoming saccade amplitude is in degrees. The long fixation flag includes durations of exactly 450 ms.
- Surprisal is in bits. Log frequency uses the Zipf scale. Word length includes attached punctuation. Word position starts at 1.
- The previous fixation comes from the full physical event stream. The previous word comes from position `word_id - 1` in the same sentence and participant's full word catalogue, even if the reader skipped it. For example, the first row in [the sample](example_rows.csv) has a previous fixation but no previous word.

## Checks

All 27239 observations from 16 participants joined to unique physical events and word rows. The 322 sentence IDs cover 317 distinct texts. We keep the original IDs. Previous word predictors are available for 26413 rows. The other 826 rows are sentence-initial. See [participant counts](participants.csv) and [reference checksums](summary.json).

The join follows the original dataset and cohort preparation scripts. We compared the public table with the archived analysis cohort by observation ID, mapping `scalp90_uv` to `scalp90_HP0.1`. All shared numeric values matched exactly after CSV parsing. The public table adds the NEMAR event ID and next fixation onset. It omits historical splits and alternative EEG measures.

The only differences in shared fields were seven text cells in sentence 140. The archived CSV has blanks where the catalogue contains the English word `None` (four current and three previous words). This release keeps the literal word. In pandas, read the CSV with `keep_default_na=False, na_values=[""]` to preserve it.
