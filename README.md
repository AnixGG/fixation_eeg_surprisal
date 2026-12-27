# Surprisal and fixation-related EEG in ZuCo 2.0

This project asks how the estimated association between word surprisal and fixation-related EEG changes when eye movements are taken into account. ZuCo 2.0 records EEG and gaze during natural reading. To study a word, we first need to identify the physical fixation and locate its onset in the EEG recording.

Two exports supply different parts of that link. The benchmark MATLAB training files contain word-indexed eye-tracking segments and sentence-level EEG. NEMAR supplies continuous BrainVision recordings and the event stream for each run. The 16 training participants appear in both exports. NEMAR also contains two other Y participants. The ten X participants in the benchmark test set have separate MATLAB files and no recording in this NEMAR release. [Corpus paper](https://aclanthology.org/2020.lrec-1.18/) · [Benchmark data and acquisition](data/README.md)

| Audit | Result |
| --- | --- |
| [MATLAB](audit/matlab/README.md) | The archived inventory contains 42 files and 18,454 sentence EEG matrices. The 32 training files and the detailed YAG sample were checked again for this release. |
| [NEMAR v1.0.0](audit/nemar/README.md) | All 2,411 manifest entries passed their checksums. The 252 runs have 128-channel headers at 500 Hz. The event tables do not carry a direct word identifier. |
| [Alignment](audit/alignment/README.md) | The bounded pilot matched 2,753 fixations across seven blocks. The later normal-reading audit matched 95,393 of 106,673 saved fixation slots across 16 participants, including 2,166 pairs inherited from the pilot. |

Of the 95,393 NR pairs, 91,010 also passed the EEG marker-clock and recording-bound checks. The reference and processing history of the stored voltages remain uncertain. Neighbouring fixations often fall within the same post-onset EEG window. These checks establish event identity and sample location within their stated coverage. Establishing which neural response contributes to a window requires further work.

The [EEG preprocessing and quality control stage](eeg/README.md) retains 27,239 first saved word fixations from 16 participants. It measures mean upper-scalp-referenced EEG 250–450 ms after fixation onset. The complete replay reproduced the archived observation IDs, QC decisions and amplitudes. The [word predictor stage](language/README.md) assigns GPT-2 surprisal, frequency, length and position to 105341 word rows. All 27239 retained EEG observations have a matching predictor row. [Reproduction and comparison with the original analyses](audit/README.md)

The [fixation-level dataset](dataset/README.md) joins the retained EEG windows to physical eye movements and word predictors. Its 27239 observations cover 322 sentence IDs and 317 distinct texts. The preceding fixation and the preceding word are identified separately.

The [v2.1 statistical protocol](protocol/README.md) defines the predictor scales and model comparisons. Its preflight reproduces the five main and three auxiliary design matrices without fitting models.

The [five main mixed models](lmm/README.md) use the same 27239 fixations. Adding all three eye movement predictors shifted the surprisal estimate by +0.00613 µV per SD (paired 95% interval −0.00153 to +0.01560). The [H1 intervals](lmm/H1.csv) leave the direction of the association uncertain. In [H2](lmm/H2.csv), only the signed difference between the shifts for previous and current fixation duration had a pointwise 95% interval that excluded zero.

In [leave-one-reader-out prediction](lmm/README.md#h3-do-eye-movement-predictors-improve-prediction-for-a-new-reader), adding all three eye movement predictors lowered pooled RMSE by 0.00121 µV. The paired 95% interval for FULL minus BASE ran from −0.00493 to +0.00239 µV. The data leave a predictive gain for new readers uncertain. Most test sentences also occurred in training.

A [supplementary ablation](ablation/README.md) tested the contribution of GPT-2 surprisal itself. In FULL, adding surprisal changed pooled RMSE by +0.000145 µV (paired 95% interval −0.000046 to +0.000406). Neither FULL nor BASE showed a clear predictive gain.
