# Word predictors

This stage assigns GPT-2 surprisal, English word frequency, word length and sentence position to the normal-reading word catalogue. It scores each distinct sentence and word segmentation once, including words without a retained EEG observation.

GPT-2 starts each sentence with token 50256. The first token is predicted from that boundary alone. Later tokens use the preceding tokens in the same sentence. Case, punctuation and whitespace are preserved after NFC normalization. Leading whitespace belongs to the following word. Every token must fit inside exactly one word span. Word surprisal is the sum of its token surprisals in bits.

Position starts at 1. Length includes attached punctuation. Frequency lookup uses the English large wordfreq dictionary after NFKC normalization, case folding and removal of punctuation at the edges. The log_frequency column uses the Zipf scale.

## Reproduce

Install the root requirements and the packages in language/requirements.txt. Run the full NR alignment first. Supply a local openai-community/gpt2 snapshot at revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. The seven required files and their SHA256 values are listed in [model.json](model.json).

```sh
python language/predictors.py --model /path/to/gpt2-snapshot
(cd language/generated && shasum -a 256 -c ../tables.sha256)
```

The program reads words_catalog.csv from the full alignment. Use --catalog to supply another location and --out to choose a new output directory. Inference uses CPU, float32, eager attention, four threads and batches of 12. The saved tables contain participant-specific predictors, token offsets and sentence keys. Six prefix checks repeat inference on shorter contexts.

The full replay reproduced 105341 participant-specific word rows, 344 distinct sentence representations and 8727 token records. All three CSV files matched the archived tables byte for byte. All 27239 retained EEG observations joined to a unique word row by participant, sentence and word position. [Example from the first YAC sentence](example_words.csv) · [Prefix checks](prefix_checks.json)
