# One row per retained fixation

The table links [EEG](../eeg/README.md), [eye movements](../audit/alignment/README.md) and [word predictors](../language/README.md). Each row describes the first saved fixation on a word during normal reading, provided it passed the EEG checks. All 27239 observations from [16 readers](participants.csv) matched one physical event and one word. We kept the original 322 sentence IDs, which cover 317 distinct texts.

## Reading a row

The previous fixation is the most recent fixation in time, wherever it landed. We find it in the full sequence of eye movements. The previous word is the one immediately before the current word in the sentence, even if the reader skipped it.

The first [example row](example_rows.csv) has a previous fixation but no previous word. That happens at the start of a sentence. We have previous word predictors for 26413 rows. The other 826 are sentence beginnings.

- The MATLAB fixation ID identifies the observation. The NEMAR ID locates the event. We also check reader, run, sentence and word IDs. The word lookup uses reader, sentence and word position.
- `scalp90_uv` is mean EEG amplitude in µV from 250 ms up to 450 ms after onset, excluding the endpoint.
- Times and durations are in seconds. A fixation lasting exactly 450 ms counts as long. Incoming saccade amplitude is in degrees.
- Surprisal is in bits and frequency uses the Zipf scale. Length includes punctuation. Positions start at 1.

## Build and check the table

After the three stages above, run these commands from the repository root.

```sh
python dataset/build_dataset.py
python dataset/verify_dataset.py
```

The builder reads three files. The options in parentheses let you supply other paths.

- `eeg/generated/cohort.csv` (`--cohort`)
- `audit/alignment/full_generated/matched_fixations.csv` (`--matches`)
- `language/generated/word_predictors.csv` (`--words`)

The default output is `dataset/generated/analysis_dataset.csv`. For another run, pass a new directory to both commands with `--out`. The verifier compares the table with the [reference checksums](summary.json).

## Comparison with the original table

We matched rows by observation ID. All shared numeric values agreed exactly after parsing the CSV, including `scalp90_uv`, originally called `scalp90_HP0.1`. This table adds the NEMAR event ID and next fixation onset. It leaves out the old sample split and alternative EEG measures.

Seven text cells differed in sentence 140. The original CSV had blanks where the catalogue contained the English word `None`, four times as the current word and three as the previous word. We kept the word. To preserve it in pandas, use `keep_default_na=False, na_values=[""]` when reading the CSV.
