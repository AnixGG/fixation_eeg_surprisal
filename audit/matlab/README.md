# What the MATLAB files contain

The files contain EEG waveforms for individual sentences, shorter segments for saved word fixations and summary measures. A fixation segment can end before the EEG window we want to measure. We therefore use the word assignments here and look up the continuous signal in [NEMAR](../nemar/README.md).

## Sentence coverage

We followed the HDF5 references in each MATLAB v7.3 file and checked the EEG and eye movement arrays for every sentence. The table counts a sentence once per reader. Some slots contain a single NaN in place of a recording.

| Files in the historical inventory | Files | Participant × sentence slots | EEG matrices (samples × 105) | Missing EEG slots |
| --- | ---: | ---: | ---: | ---: |
| Train, normal reading (NR) | 16 | 5584 | 5385 | 199 |
| Train, task-specific reading (TSR) | 16 | 6240 | 5939 | 301 |
| Benchmark test | 10 | 7390 | 7130 | 260 |

The [file inventory](file_inventory.csv) gives counts by reader. The [field list](nested_fields.json) includes a closer look at the first entries for YAG and XAH. For YAG, 349 normal reading and 390 task-specific slots correspond to 663 distinct sentence texts. The test export gives sentence IDs but lacks the word text fields present in the training files. We could not reliably recover the corresponding test texts.

The sentence arrays have 105 columns in the order read by h5py. We could not verify the electrode names, recover the samples between sentences or identify run boundaries. The field name `rawData` tells us little about prior filtering or referencing.

## Can we locate a fixation?

In [five sentences from YAG](yag_sentences.csv), the median time step between gaze samples was 2 ms. We located all 207 saved fixation onsets on their sentence time axes. Of 202 consecutive pairs within sentences, 189 began less than 500 ms apart. Some short fixations and fixations without a word assignment may be missing from this sequence.

For the word *Henry*, the [indexing check](sample_checks.json) returned 101 samples by 105 columns from 300 through 500 ms, including both endpoints. We used three unnamed columns to check the arithmetic. This example does not identify a scalp region.

## Repeat the check

For the 32 training files, run the first command. The second requires both benchmark splits.

```sh
python audit/matlab/audit_zuco2_n400.py --train-only
```

```sh
python audit/matlab/audit_zuco2_n400.py --out audit/matlab/generated_all
```

We reproduced the training inventory, the YAG field names, all five sentence checks and the sample values exactly. The ten test rows come from the earlier inventory. Only file sizes and recorded hashes were available for comparison.
