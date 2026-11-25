# Fixation-related EEG and quality control

A word-level MATLAB fixation segment can end before the EEG window of interest. The [alignment audit](../audit/alignment/README.md) places its onset on a continuous NEMAR run. This stage takes the first saved fixation of each word during normal reading and measures mean EEG amplitude 250–450 ms after onset. The resulting cohort has **27,239 observations from 16 participants and 322 sentence IDs**.

## Signal and time window

The EEG protocol was frozen on 20 October 2026 and carried into the 2 November analysis. Development-set signal diagnostics informed the choice before any regression of EEG on surprisal. The upper-scalp reference defines a reproducible spatial contrast despite uncertainty about the reference of the stored voltages. The 0.1 Hz high-pass setting retained the historical primary filter. Slow levels remained sensitive to high-pass filtering. [Frozen EEG settings](processing.json)

Each 500 Hz BrainVision binary is read as multiplexed little-endian float32. The header calibration is 0.1 µV per stored unit. The code forms the continuous mean of the 90 template electrodes with z ≥ 20 mm, then removes the run median from each signal, including that reference trace. A 50 Hz notch (Q = 30), second-order Butterworth high-pass (0.1 Hz) and fourth-order Butterworth low-pass (30 Hz) form one stack of second-order sections. SciPy applies that stack forward and backward over the whole run using its default edge padding. The original time axis is preserved.

The ROI contains E31, E54, E55, E61, E62, E78, E79 and E80 with equal weights. The primary signal is the mean of these eight filtered channels minus the filtered upper-scalp mean. For each fixation, the code takes the half-open interval [250, 450) ms using the actual sample times. Both boundaries use the original rule `ceil((onset_s + offset_s) × 500 − 1e−7)`. This gives 100 samples even when onset falls between EEG samples. The window has to fit inside the recording and the same presentation. No epoch baseline is subtracted. [Channel membership](channel_membership.csv)

![Upper-scalp reference and eight ROI electrodes on the template montage](montage_reference.png)

## Quality checks and selection

Channel checks inspect nonfinite samples, exact plateaus of at least 5 s, and non-overlapping 5 s chunks with peak-to-peak range below 0.5 µV. Technical flags affected E120 in seven runs and E126 in five. All eight ROI channels and all 90 reference positions were available throughout. The template coordinates agree across participants. Individual head digitisation could not be established.

QC first uses the stored reference. In each 1 s bin a nonfinite ROI value, a channel range above 200 µV or a successive-sample change above 50 µV masks the bin and 20 s on either side. The first and last 20 s of each run are also masked. The entire [−100, 500) ms QC epoch must survive, with a maximum within-channel range of 150 µV. A blink intersecting [−300, 700) ms around onset excludes the event. For the surviving cohort, the interval mask and epoch range are calculated again using the eight rereferenced ROI channels. No minimum fixation duration or low-frequency diagnostic cutoff is added.

| Selection step | Remaining | Removed here |
| --- | ---: | ---: |
| Saved MATLAB NR fixation slots | 106,673 | |
| Confirmed MATLAB–NEMAR pairs | 95,393 | 11,280 |
| First saved fixation of each word | 62,830 | 32,563 |
| Verified EEG event chain | 59,898 | 2,932 |
| Primary window within recording and presentation | 57,397 | 2,501 |
| Complete physical and archived lexical covariates | 57,397 | 0 |
| Native-reference interval, epoch-range and blink checks | 27,946 | 29,451 |
| Additional upper-scalp90 QC | **27,239** | **707** |

All 62,830 first-fixation windows fit inside their EEG binaries. The 2,501 window losses among chain-eligible events came from presentation boundaries. At the native QC step, 22,367 events touched a masked interval or run edge, 13,565 intersected a blink guard and 1,721 failed the epoch-range check. These reasons overlap. At the last step, 702 events failed the new mask and five more exceeded the epoch range. [Selection funnel](selection_funnel.csv) · [Exclusion reasons and denominators](exclusion_reasons.csv)

Participants contributed 196–4,164 retained observations each. Across observations, the mean amplitude was 0.496 µV, the sample SD was 4.302 µV and the median was 0.450 µV. Across the 112 runs, the archived native-reference spectral check gave a median reduction of 39.32 dB in 49–51 Hz power after the notch, measured before the low-pass. The plot retains the participant split used when the protocol was fixed. [Participant counts and amplitudes](participants.csv) · [Run-level QC and line power](run_qc.csv)

![Native and upper-scalp QC counts by participant in the original protocol groups](participant_selection.png)

## Reproduction

Use the [data layout](../data/README.md), the pinned requirements and the completed NR alignment. From the repository root run

```sh
python eeg/preprocess.py
python eeg/verify_replay.py
```

The first command reads the previous stage’s matched_fixations.csv and the NEMAR binaries. The input hash restricts replay to the exact alignment for which the archived lexical completeness check passed for all 62,830 candidates. The code reapplies physical covariate checks without computing word predictors. Use `--alignment` and `--nemar` for other input locations, and `--out` on both commands for a fresh output directory. The generated files include channel checks, per-sample masks, all first-fixation decisions and the retained EEG table keyed by observation_id.

The release replay started from all 112 NR binaries and the archived output of the public alignment algorithm. Every channel flag, both continuous masks, bad-bin starts, window boundaries, observation ID and event QC decision agreed with the archived EEG stage. Both masks were compared at 17,849,795 sample times. The numeric comparison used an absolute tolerance of 10⁻⁷ µV and zero relative tolerance, following the original native-signal recalculation check. The maximum difference was **0 µV** for the primary amplitude across all 27,239 retained IDs. The ID digest also matched the 2 November preflight. The second command checks exact fingerprints for a repeat with the pinned environment. [Comparison record](reproduction.json)

The public runner reuses the NEMAR header reader. Channel checks come from the original pilot code, native event selection from the main pipeline’s eeg.py and dataset.py, and the filtered reference, window extraction and second mask from the validation stage’s validate.py. The final intersection follows setup_stage.py. The two figures are copies of the earlier montage and participant-selection diagnostics. The spectral columns in run_qc.csv come from the archived signal diagnostics.

## Interpretation

The measure is fixation-related EEG in an N400-associated interval. The first fixation saved for a word can follow an earlier physical fixation. At the millisecond precision of the event stream, the next physical fixation began before 450 ms for 25,677 of the 27,239 retained observations (94.27%). Activity from neighbouring fixations and eye movements can contribute to the same window. The blink guard does not establish removal of residual ocular artifacts. The primary processing used neither ICA nor deconvolution. Source filter and reference history, sensitivity of slow voltages to filtering, and unequal retention across readers constrain physiological interpretation.
