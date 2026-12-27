# Continuous EEG and eye movements in NEMAR

NEMAR release v1.0.0 covers 18 readers, two tasks and seven runs per task. Each run has a BrainVision header, marker file and EEG binary, along with an event table and a compressed gaze recording.

## Recording coverage

Our first download was missing 315 files and had two incomplete EEG recordings. We kept [both inventories](coverage.csv) so the early counts are easy to distinguish from the complete release.

| Inventory | Early download | Completed v1.0.0 |
| --- | ---: | ---: |
| BrainVision triplets matching manifest sizes | 235 | 252 |
| Available events.tsv files | 248 | 252 |
| Fixation / saccade / blink rows | 275608 / 275509 / 21644 | 280727 / 280629 / 22063 |
| Continuous eye-tracking files | 1 | 252 |

The [run records](run_inventory.csv) list sample counts, durations and available files. We counted 248 event tables in the early copy. An earlier written summary gave 246, but the saved run records and a repeat of the check both gave 248.

All 252 headers list 128 channels (E1-E128) sampled at 500 Hz. The binaries store interleaved 32-bit floating-point values. We calculated the number of samples from the file sizes and checked every marker position. All markers fell inside the recordings. Four event tables had onsets more than 100 ms beyond the final EEG sample.

The 36 word tables contain 263102 rows. They lack a unique key for looking up a fixation onset, so we [matched the events separately](../alignment/README.md).

## What the headers leave unclear

The task metadata names Cz as the reference. The sidecar for YAG gives `n/a`, and Cz does not appear among the stored channels. We checked [calibration and sample indexing](header_and_probe.json) in the first normal reading run for YAG. These checks cannot establish earlier filtering, rereferencing or the absolute accuracy of event timing.

## How soon does the next fixation start?

For YAG, YDG and YIS we measured the time between consecutive fixation onsets within each presentation in the first normal reading run. We included fixations with no word assignment. Short intervals mean that another fixation can begin inside the EEG window.

![Time between fixation onsets in three normal reading runs](fixation_intervals.png)

## Repeat the checks

```sh
python audit/nemar/audit_nemar_nm000279.py
python audit/nemar/plot_intervals.py
```

The first command checks the full inventory. The second reproduces the figure and [interval counts](fixation_intervals.json) from the event tables alone.
