# Checking the recordings

The MATLAB files tell us which word a reader looked at. The NEMAR files tell us when the eyes moved and where to find that moment in the EEG. We checked each [export](../data/README.md) separately before linking them.

1. [MATLAB](matlab/README.md) checks which sentences have EEG samples and how the export stores fixations on words.
2. [NEMAR](nemar/README.md) checks the continuous recordings, markers and eye movement events across 252 runs.
3. [Alignment](alignment/README.md) pairs each saved word fixation with a physical event where the timing and gaze data support a unique match.

## Run the inventories

These checks are optional if you only want to build the analysis table. Run them from the repository root. They write detailed results to new local directories. The small tables here summarise the original checks.

```sh
python audit/matlab/audit_zuco2_n400.py --train-only
python audit/nemar/audit_nemar_nm000279.py
python audit/nemar/plot_intervals.py
```

To build the table, run [both alignment steps](alignment/README.md#reproduction). The first checks a small set of runs. The second uses those results to cover normal reading for all 16 readers.

## What we checked again

On 18 November 2026 we compared the outputs with the original audit records.

- All 32 MATLAB training records matched, including the detailed checks for YAG. The hashes of the 16 normal reading files matched those used for alignment. For the ten test files we had only the earlier records of file sizes and hashes.
- We reconstructed the incomplete NEMAR download from its 2096 paths, including two truncated recordings. The inventory and the fixation interval summaries for three runs matched the earlier checks. For the completed download we verified all 2411 files and compared run IDs, sizes, sample counts, durations, rates and channels for all 252 runs.
- We compared every alignment decision, both event IDs, word assignments, time differences, neighbouring events, EEG sample indices and flags. The four pilot tables and eight files from the full audit matched [the original checksums](alignment/reference_tables.sha256). We excluded elapsed time when comparing summaries.
