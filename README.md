# Robustness of the relationship between contextual word predictability and N400 amplitude while controlling for eye movements.

Do more surprising words elicit a more negative EEG response during reading? We asked how much that relationship changes when we account for eye movements.

We studied natural reading in [ZuCo 2.0](https://aclanthology.org/2020.lrec-1.18/), which records eye movements and EEG together. We used GPT-2 to estimate how surprising each word was given the preceding words in its sentence. We then measured mean EEG amplitude from 250 to 450 ms after the first fixation saved for that word.

## What we found

We analysed 27239 fixations from 16 readers. Each additional standard deviation of surprisal (about 6.11 bits) was associated with an estimated change of -0.02567 µV in EEG amplitude. The estimate was -0.01954 µV after we accounted for how long the previous and current fixations lasted and how far the eyes moved between them.

The difference was +0.00613 µV, with a paired 95% confidence interval from -0.00153 to +0.01560 µV. Both coefficient intervals also included zero. We cannot tell whether the association is negative or whether it stays the same after adjustment.

Of the three eye movement measures, current fixation duration shifted the estimate most. The [model comparisons](lmm/README.md) show how uncertain that ranking is. Adding eye movements did not clearly improve prediction for a new reader. [Adding surprisal](ablation/README.md) to models without it gave no clear improvement either.

In 94.27% of observations, the next fixation began before the window ended. Responses to nearby fixations can overlap, so we cannot isolate the N400 from this measure alone.

## From recordings to results

1. The MATLAB files identify the words. NEMAR provides continuous EEG and the timing of eye movements for the same corpus. We [matched 95393 of 106673 saved fixation slots](audit/README.md) during normal reading.
2. We [checked the EEG](eeg/README.md) and [scored the words](language/README.md). Each row in the [analysis table](dataset/README.md) links one retained fixation to its EEG window, eye movements and word predictors.
3. The [analysis plan](protocol/README.md) defines the five models and their comparisons. The [additional checks](auxiliary/README.md) examine fixation duration, the preceding word and patterns in the residuals.

## Reproduce the analysis

Run the commands below from the repository root in the same shell. Start with a fresh checkout. Stop if a command fails or a checksum differs. The recordings, GPT-2 weights and generated tables stay on your machine.

If you already have the exact analysis table, install only `requirements.txt` and skip to [Fit and verify](#fit-and-verify). To inspect existing results, see [Check a completed run](lmm/README.md#check-a-completed-run).

### Set up

We used Python 3.14 on macOS with a POSIX shell, `curl` and `shasum`. Allow about 58 GB for both exports and GPT-2, plus space for temporary files and results.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r language/requirements.txt
python -m pip check
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### Get the inputs

The [download scripts](data/README.md) check the files and save them under `data/local/`. You can also [use existing files](data/README.md#existing-files). If you have the same GPT-2 snapshot, set `MODEL` to its directory and skip the last command.

```sh
python data/download_train.py
python data/download_nemar_missing.py
MODEL="$PWD/data/local/gpt2"
hf download openai-community/gpt2 model.safetensors config.json generation_config.json \
  merges.txt tokenizer.json tokenizer_config.json vocab.json \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e --local-dir "$MODEL"
```

### Build the fixation table

Run the pilot first. The full alignment uses its clock estimates and confirmed matches. The separate [source inventories](audit/README.md) are optional.

```sh
python audit/alignment/audit_zuco2_alignment.py
python audit/alignment/integration.py
(cd audit/alignment && shasum -a 256 -c reference_tables.sha256)
python eeg/preprocess.py
python eeg/verify_replay.py
python language/predictors.py --model "$MODEL"
(cd language/generated && shasum -a 256 -c ../tables.sha256)
python dataset/build_dataset.py
python dataset/verify_dataset.py
python protocol/preflight.py
```

The checks cover 12 alignment files and three word tables. Expect 105341 word rows and 27239 retained fixations. The final command checks eight model designs before fitting.

### Fit and verify

If you skipped the previous step, put the table at `dataset/generated/analysis_dataset.csv` and run `python protocol/preflight.py` first. Use `--jobs 1` if memory is limited.

```sh
python -m lmm.fit
python -m lmm.bootstrap --jobs 2
python -m lmm.h1
python -m lmm.h2
python -m lmm.cv --jobs 3
python -m lmm.h3
python -m auxiliary.fit --jobs 2
python -m auxiliary.score
python -m auxiliary.plot
python -m lmm.quality_check
python -m lmm.plot
```

The separate test of surprisal uses the predictions from H3.

```sh
python -m ablation.fit --jobs 3
python -m ablation.score
python -m ablation.plot
```

## What we reproduced

We repeated the analysis in a fresh clone on Apple silicon with Python 3.14.0. We started with local copies of the 32 MATLAB training files, 2411 NEMAR files and seven GPT-2 files. We did not repeat the network downloads or use the optional benchmark test set.

The rebuilt table matched its [checksum](dataset/summary.json). The [comparison of two runs](lmm/README.md#compare-two-runs) covered 16000 bootstrap fits and 136195 predictions for readers left out of training. Including the separate surprisal test, all 120 sets of fitted model arrays matched exactly. The 99 CSV and 50 JSON files matched byte for byte on this system.
