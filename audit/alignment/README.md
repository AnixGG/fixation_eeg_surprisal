# Matching words to EEG events

A MATLAB fixation ID such as `YAC/NR/s1/w1/f1` tells us which word the reader looked at. A NEMAR ID such as `YAC/NR/run1/events_row17` tells us when the fixation began. The [example pairs](example_pairs.csv) show both IDs and the corresponding EEG sample. The TSV header counts as row 1. EEG samples and byte offsets start at zero.

## How many fixations matched?

| Scope | Bounded pilot | Extended NR audit |
| --- | ---: | ---: |
| Participants | 3 | 16 |
| Participant × task × run blocks | 7 | 112 |
| Participant × sentence slots examined | 92 | 5584 |
| Saved MATLAB fixation slots | 2829 | 106673 |
| Matched | 2753 | 95393 |
| Ambiguous / unmatched / invalid | 0 / 0 / 76 | 728 / 395 / 10157 |

The [pilot](pilot_blocks.csv) covered normal reading (NR) runs 1 and 4 for YAG, YDG and YIS, plus task-specific reading run 1 for YAG. We used separate sentences to set and check the clock offsets.

The [full audit](full_summary.json) covered all 349 normal reading slots for each of the 16 readers and 105341 word positions. Its 95393 matches already include 2166 pairs from the pilot. We checked each of those pairs again against the MATLAB segment hash, fixation ID and NEMAR onset.

![Share of saved fixations matched in each normal reading run](full_coverage.png)

## How we matched the clocks

We looked for the same sequence of fixations across several words in both exports. Within a run, the two clocks had to agree after adding a single offset. We searched near the start, middle and end of each of the seven normal reading ranges.

A calibration sentence needed at least six matching points across three words and at least one second. The next best offset group had to have fewer than half as many points. We required three qualifying sentences spanning at least 60 seconds. Each timing error had to be within 4 ms.

## How we accepted a match

The [matching rules](matching.json) require the expected word and presentation, a unique pairing and the correct time order. For each new pair we checked four things.

- Onset times differed by at most 4 ms after clock conversion.
- The MATLAB segment span was within 4 ms of the NEMAR duration plus 2 ms.
- The gaze positions were within 2 pixels by Euclidean distance. We excluded the final sample when averaging MATLAB gaze.
- The surrounding sequence supported at least four matches across three words and at least one second.

We kept [the reason for each decision](decision_reasons.csv), including competing matches, inconsistent metadata and weak sequence support. A slot with unusable `rawET` was invalid.

The clocks agreed in [99 of 112 runs](full_blocks.csv). Among accepted matches, the largest absolute onset difference was 2 ms. All 198 control sequences from the wrong reader or run failed the matching rules.

We [checked the event sequence](physical_event_checks.csv) for every match, including fixation duration, the preceding and following fixations and the incoming saccade where available. The saccade had to end 0 to 4 ms before onset. We found no discrepancies in these checks.

## Finding the EEG sample

We rounded to the nearest sample with `floor(onset_s × Hz + 0.5)` and multiplied the index by the frame size for the byte offset. All 95393 indices fell inside the EEG files.

Only 91010 pairs also passed the marker checks. In runs 3 to 6 for YTL, the times agreed but the marker codes did not map uniquely to the triggers. The 4383 affected pairs keep their word assignments and carry `EEG_chain_eligible=False`. [EEG quality checks](../../eeg/README.md) come later.

## Reproduction

```sh
python audit/alignment/audit_zuco2_alignment.py
python audit/alignment/integration.py
(cd audit/alignment && shasum -a 256 -c reference_tables.sha256)
```

The second command reads `matches.csv` and `evidence.json` from the pilot. Each step writes to its own directory. For other locations, set `--out` on each command and pass the pilot directory to the second with `--pilot`.

All four pilot CSVs and eight files from the full audit matched their checksums. To redraw the figure from `full_blocks.csv`, run `python audit/alignment/plot_coverage.py`.
