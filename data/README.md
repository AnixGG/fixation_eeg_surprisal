# Getting the data

The [benchmark authors](https://github.com/norahollenstein/zuco-benchmark/blob/main/get_data.sh) distribute ZuCo 2.0 across several OSF projects. We use two exports of the same recordings.

- The MATLAB training files contain word and sentence data for 16 readers. The `Features` folders hold one file per reader for [normal reading](https://osf.io/2abup/) and one for [task-specific reading](https://osf.io/6etg8/). We use normal reading for the models.
- [NEMAR nm000279](https://data.nemar.org/nm000279/v1.0.0/manifest.json) provides continuous EEG and eye movement events for 18 readers, including all 16 in the MATLAB training set. We use release v1.0.0.

[OSF d7frw](https://osf.io/d7frw/) holds the separate benchmark test set on Dropbox. Its ten readers have IDs starting with X. They have no recordings in this NEMAR release. You only need these files to repeat the original 42-file MATLAB inventory.

## Download

[Set up the environment](../README.md#set-up) first. Run both commands from the repository root.

```sh
python data/download_train.py
python data/download_nemar_missing.py
```

The training files take 37781055178 bytes and NEMAR takes 19698373353 bytes. For the optional test set, run `python data/download_zuco.py` and allow another 37.32 GB. The [GPT-2 download](../README.md#get-the-inputs) is separate.

The training script uses `osfclient` and checks each file against [train_files.json](train_files.json). It skips verified files and restarts interrupted files from the beginning. The Dropbox and NEMAR scripts use `curl` and can resume partial downloads. They verify files before moving them into place. The NEMAR script keeps a copy of any file it replaces. Give it a new `--out` directory after a completed run.

## Existing files

By default the scripts expect this layout under `data/local/`.

```text
data/train/resultsYAC_NR.mat
data/train/resultsYAC_TSR.mat
...
data.nemar.org/nm000279/v1.0.0/dataset_description.json
data.nemar.org/nm000279/v1.0.0/sub-YAC/eeg/
...
```

If your files are elsewhere, point `ZUCO2_INPUT_ROOT` to the directory containing both `data/` and `data.nemar.org/`. The audits and EEG code read this variable. The download scripts take a separate destination.

```sh
export ZUCO2_INPUT_ROOT="/path/to/exports"
python data/download_train.py --verify-only --destination "$ZUCO2_INPUT_ROOT/data/train"
```

For a read-only inventory, run `python audit/nemar/audit_nemar_nm000279.py`. It checks metadata and selected hashes. To verify every checksum and replace missing or damaged NEMAR files, use a writable copy.

```sh
python data/download_nemar_missing.py \
  --destination "$ZUCO2_INPUT_ROOT/data.nemar.org/nm000279/v1.0.0" \
  --out data/download_state_recheck
```

We verified all 32 training files and all 2411 entries in [the NEMAR manifest](nemar_manifest.json) locally. The NEMAR log in `completion.json` showed zero transfers. For the ten test files we could only compare the earlier verification records with [the Dropbox hashes](zuco_test_manifest.json).
