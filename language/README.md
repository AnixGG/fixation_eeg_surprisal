# Estimating how surprising each word is

We use GPT-2 to estimate the probability of a word given the words that precede it in the sentence. Surprisal is the negative base-2 logarithm of that probability. A word with half the probability has one extra bit of surprisal.

We scored each distinct sentence and word segmentation once. This includes words with no usable EEG window, because they still form part of the context for later words. The [first sentence for YAC](example_words.csv) shows the values assigned to each word.

## From tokens to words

Each sentence starts with token 50256. The model predicts the first token from that boundary alone. Later tokens use only the preceding context in the sentence. We repeated [six predictions on shorter prefixes](prefix_checks.json) to check this.

We normalised text to NFC and kept case, punctuation and spacing. Leading spaces belong to the following word. Each GPT-2 token must fit within one word span. We add the token surprisals to get the word score.

Word positions start at 1. Length includes attached punctuation. For frequency lookup we applied NFKC, folded case and removed punctuation from the ends. We used the large English dictionary in `wordfreq` and stored the Zipf score in `log_frequency`.

## Reproduce the scores

Install [both requirements files](../README.md#set-up), complete [alignment](../audit/alignment/README.md) and [download GPT-2](../README.md#get-the-inputs). We used `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The script verifies the seven files against [model.json](model.json) and runs offline.

```sh
MODEL="$PWD/data/local/gpt2"
python language/predictors.py --model "$MODEL"
(cd language/generated && shasum -a 256 -c ../tables.sha256)
```

If your snapshot is elsewhere, change `MODEL` to the directory containing `model.safetensors` and its six accompanying files. The script reads `words_catalog.csv` from alignment. Use `--catalog` and `--out` to change paths. We ran on the CPU with float32, eager attention, four threads and batches of 12.

The three CSVs matched the original files byte for byte. They contain 105341 word rows across readers, 344 distinct sentence representations and 8727 token records. Each of the 27239 EEG observations matched one word by reader, sentence and position.
