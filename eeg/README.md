# Measuring EEG after a fixation

We measured mean EEG amplitude from 250 ms up to, but excluding, 450 ms after the first fixation saved for each word. After quality checks, 27239 fixations remained from 16 readers and 322 sentence IDs.

A word segment in MATLAB can end before 450 ms. We therefore used the [matched onset](../audit/alignment/README.md) to read the full window from the continuous NEMAR recording.

## Signal and reference

We chose the [EEG settings](processing.json) on 20 October 2026 after inspecting the development recordings and before fitting models with surprisal. We kept these settings throughout the main analysis. The original reference remains uncertain, so we measured a difference between two groups of electrodes.

We averaged E31, E54, E55, E61, E62, E78, E79 and E80 with equal weights. From this we subtracted the mean of [90 upper scalp electrodes](channel_membership.csv) with template height z ≥ 20 mm. All these channels were available in every run. The coordinates matched across readers. We could not verify individual head measurements.

![Eight electrodes of interest and the upper scalp reference](montage_reference.png)

## Processing each run

1. Read the interleaved little-endian float32 samples at 500 Hz. The header gives 0.1 µV per stored unit.
2. Form the continuous reference trace. Subtract the run median from each signal, including that trace.
3. Apply a 50 Hz notch (Q = 30), a second-order Butterworth high-pass filter at 0.1 Hz and a fourth-order Butterworth low-pass filter at 30 Hz. SciPy applies the combined second-order sections forward and backward over the full run with default edge padding.
4. Subtract the filtered reference from the mean of the eight filtered channels. Average the 100 samples in the window. We did not subtract an epoch baseline.

Both sample boundaries use `ceil((onset_s + offset_s) × 500 - 1e-7)`. This keeps the original time axis even when a fixation starts between samples. The window must fit inside the recording and the same stimulus presentation.

## Which fixations remained?

| Selection step | Remaining | Removed here |
| --- | ---: | ---: |
| Saved MATLAB NR fixation slots | 106673 | |
| Confirmed MATLAB-NEMAR pairs | 95393 | 11280 |
| First saved fixation of each word | 62830 | 32563 |
| Verified EEG event chain | 59898 | 2932 |
| Primary window within recording and presentation | 57397 | 2501 |
| Complete physical and archived lexical covariates | 57397 | 0 |
| Native-reference interval, epoch-range and blink checks | 27946 | 29451 |
| Additional upper-scalp90 QC | 27239 | 707 |

All 62830 first fixation windows fit inside their recordings. We excluded 2501 windows because they crossed a presentation boundary. The [selection counts](selection_funnel.csv) follow the checks in order. A fixation can fail more than one [quality criterion](exclusion_reasons.csv).

We checked channels for nonfinite values, constant stretches of at least 5 seconds and non-overlapping 5 second segments with a range below 0.5 µV. We flagged E120 in seven runs and E126 in five.

For the first pass we used the stored reference. We marked a one second interval if a channel of interest had a nonfinite value, a range above 200 µV or a change above 50 µV between samples. We excluded 20 seconds on either side and at both ends of each run.

- The full interval from -100 to 500 ms had to avoid marked samples. This excluded 22367 events.
- The range within each channel over that interval could be at most 150 µV. A total of 1721 events exceeded it.
- A blink between -300 and 700 ms excluded the fixation. This affected 13565 events.

These intervals exclude the right endpoint. We repeated the interval and range checks after rereferencing the eight channels. Another 702 fixations failed the interval check and five more failed the range check. We used no minimum fixation duration or extra cutoff for slow drift.

## What the signal looks like

[Individual readers](participants.csv) contributed between 196 and 4164 observations. The mean amplitude was 0.496 µV, the sample SD was 4.302 µV and the median was 0.450 µV. Across [112 runs](run_qc.csv), the median reduction in 49-51 Hz power after the notch was 39.32 dB, measured before low-pass filtering. The figure keeps the original development groups. The models use all 16 readers.

![Fixations retained before and after the second quality check by reader](participant_selection.png)

An earlier physical fixation can be missing from the saved word sequence. In 25677 of the 27239 retained observations (94.27%), the next physical fixation began before 450 ms. Nearby responses and eye movements may contribute to the signal. Blink exclusion cannot remove every ocular artifact, and slow voltages depend on the filter settings. We used neither ICA nor deconvolution.

## Repeat the checks

After [downloading the data](../data/README.md) and completing both alignment steps, run these commands from the repository root.

```sh
python eeg/preprocess.py
python eeg/verify_replay.py
```

The first command reads `matched_fixations.csv` and the NEMAR binaries. The hash identifies the exact alignment for which we checked word predictors on all 62830 candidates. The program checks the eye movement fields again. It saves channel flags, sample masks, decisions and the retained rows keyed by `observation_id`.

Use `--alignment` and `--nemar` for other input locations. Pass the same fresh `--out` directory to both commands for a repeat. The second command checks the output hashes.

We [compared the results](reproduction.json) with the original processing of all 112 runs. Every channel flag, interval boundary, window, observation ID and decision agreed. Both masks matched at 17849795 sample times. The absolute tolerance was 1e-7 µV with zero relative tolerance. The largest amplitude difference was 0 µV.
