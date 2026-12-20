"""Local GPT-2 word surprisals with strict character/token alignment."""

import argparse
import hashlib
import json
import os
import unicodedata
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import wordfreq
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent


def normalize_text(text):
    return unicodedata.normalize("NFC", text)


def frequency_form(word):
    normalized = unicodedata.normalize("NFKC", word)
    word = normalized.casefold()
    start_idx = 0
    end_idx = len(word)
    while start_idx < end_idx and unicodedata.category(word[start_idx]).startswith("P"):
        start_idx += 1
    while end_idx > start_idx and unicodedata.category(word[end_idx - 1]).startswith("P"):
        end_idx -= 1
    return word[start_idx:end_idx]


def word_spans(text, words):
    spans = []
    cursor = 0
    for word in words:
        start_with_spaces = cursor
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not word or not text.startswith(word, cursor):
            raise ValueError(
                f"word mismatch at{cursor}: {word!r}, text={text[cursor : cursor + 40]!r}"
            )
        end_idx = cursor + len(word)
        spans.append((start_with_spaces, end_idx, cursor))
        cursor = end_idx
    if text[cursor:].strip():
        raise ValueError("unassigned sentence suffix: " + repr(text[cursor:]))
    return spans


def token_word_map(offsets, spans):
    tokens, words = offsets, spans
    token_word = []
    for start_token_idx, end_token_idx in tokens:
        if end_token_idx <= start_token_idx:
            raise ValueError(f"ambiguous/unassigned token span{(start_token_idx, end_token_idx)}")

        possibles = []
        for i, word in enumerate(words):
            if word[0] <= start_token_idx and end_token_idx <= word[1]:
                possibles.append(i)
        if len(possibles) != 1:
            raise ValueError(f"ambiguous/unassigned token span{(start_token_idx, end_token_idx)}")
        token_word.append(possibles[0])

    if set(token_word) != set(range(len(words))):
        raise ValueError("word without a token")
    return token_word


def language_catalog(path):
    words = pd.read_csv(path, keep_default_na=False)
    catalog = {}
    keys = []
    failures = []
    sentences = words.groupby(["participant_id", "sentence_id"], sort=True)
    for (participant, sentence_id), group in sentences:
        ordered_words = group.sort_values("word_id")
        text = normalize_text(str(ordered_words.iloc[0]["sentence_text"]))
        sentence_words = [normalize_text(str(word)) for word in ordered_words["word"]]
        content = json.dumps([text, sentence_words], ensure_ascii=False)
        key = hashlib.sha256(content.encode()).hexdigest()
        keys.append(
            {"participant_id": participant, "sentence_id": sentence_id, "language_key": key}
        )
        if key in catalog:
            continue
        try:
            spans = word_spans(text, sentence_words)
            state = "exact"
        except ValueError as exc:
            spans = []
            state = str(exc)
            failures.append(
                {
                    "language_key": key,
                    "example_participant": participant,
                    "sentence_id": sentence_id,
                    "reason": state,
                }
            )
        catalog[key] = {
            "text": text,
            "words": sentence_words,
            "spans": spans,
            "status": state,
            "example_participant": participant,
            "sentence_id": sentence_id,
        }
    return words, catalog, keys, failures


def model_load(path):
    info = json.loads((HERE / "model.json").read_text())
    for entry in info["files"]:
        with (path / entry["file"]).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != entry["sha256"]:
                raise ValueError(f"Unexpected GPT-2 file: {entry['file']}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
    )
    model = model.to("cpu").eval()
    config = model.config
    assert config.n_layer == 12 and config.n_embd == 768 and config.n_head == 12
    torch.manual_seed(20261019)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return tokenizer, model


def token_surprisals(model, sequences):
    width = max(map(len, sequences)) + 1
    ids = torch.full((len(sequences), width), 50256, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(sequences):
        length = len(sequence) + 1
        ids[i, :length] = torch.tensor([50256] + sequence)
        mask[i, :length] = 1

    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits = output.logits[:, :-1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        target = ids[:, 1:].unsqueeze(-1)
        target_log_probs = log_probs.gather(-1, target)
        token_log_probs = target_log_probs.squeeze(-1)
        surprisal = -token_log_probs / np.log(2)
        bits = surprisal.cpu().numpy()

    result = []
    for i, sequence in enumerate(sequences):
        result.append(bits[i, : len(sequence)].astype(float))
    return result


def encode_sentences(catalog, tokenizer, model, failures):
    valid = []
    for key, sentence in catalog.items():
        if sentence["status"] != "exact":
            continue
        encoded = tokenizer(sentence["text"], add_special_tokens=False, return_offsets_mapping=True)
        try:
            if len(encoded["input_ids"]) + 1 > model.config.n_positions:
                raise ValueError("context length would exceed1024; no truncation allowed")
            token_word = token_word_map(encoded["offset_mapping"], sentence["spans"])
        except ValueError as exc:
            failures.append(
                {
                    "language_key": key,
                    "sentence_id": sentence["sentence_id"],
                    "reason": str(exc),
                }
            )
            continue
        decoded = tokenizer.decode(encoded["input_ids"], clean_up_tokenization_spaces=False)
        assert decoded == sentence["text"], key
        valid.append((key, sentence, encoded, token_word))
    return valid


def add_tokens(token_rows, key, sentence, encoded, token_word, bits, tokenizer):
    for token_idx, token_id in enumerate(encoded["input_ids"]):
        span = encoded["offset_mapping"][token_idx]
        word_idx = token_word[token_idx]
        token_bits = bits[token_idx]
        token_rows.append(
            {
                "language_key": key,
                "example_sentence_id": sentence["sentence_id"],
                "word_id": word_idx + 1,
                "word": sentence["words"][word_idx],
                "token_index": token_idx,
                "token_id": token_id,
                "token_string": tokenizer.convert_ids_to_tokens(token_id),
                "char_start": span[0],
                "char_end": span[1],
                "token_surprisal_bits": token_bits,
                "prefix_token_count_including_BOS": token_idx + 1,
                "alignment_status": "exact",
            }
        )


def add_words(word_rows, key, sentence, token_word, bits):
    for curr_word_idx, word in enumerate(sentence["words"]):
        token_indices = []
        for i, word_idx in enumerate(token_word):
            if word_idx == curr_word_idx:
                token_indices.append(i)
        normalized_word = frequency_form(word)
        frequency = 0.0
        zipf = 0.0
        if normalized_word:
            frequency = wordfreq.word_frequency(normalized_word, "en", wordlist="large", minimum=0)
            zipf = wordfreq.zipf_frequency(normalized_word, "en", wordlist="large", minimum=0)
        surprisal = float(np.sum(bits[token_indices]))
        word_rows.append(
            {
                "language_key": key,
                "word_id": curr_word_idx + 1,
                "word": word,
                "word_position": curr_word_idx + 1,
                "surprisal": surprisal,
                "token_count": len(token_indices),
                "log_frequency": zipf,
                "frequency_per_token": frequency,
                "frequency_zero": frequency == 0,
                "frequency_normalized_word": normalized_word,
                "word_length": len(word),
                "word_length_lexical": len(normalized_word),
                "alignment_status": "exact",
            }
        )


def check_prefix(checks, key, sentence, encoded, bits, word_rows, model):
    tokens = encoded["input_ids"]
    cut = max(1, len(tokens) // 2)
    prefix = token_surprisals(model, [tokens[:cut]])[0]
    differences = abs(prefix - bits[:cut])
    error = float(np.max(differences))
    assert error < 1e-4, (key, error)
    sentence_rows = word_rows[-len(sentence["words"]) :]
    word_sum = sum(row["surprisal"] for row in sentence_rows)
    token_sum = float(np.sum(bits))
    checks.append(
        {
            "language_key": key,
            "sentence_id": sentence["sentence_id"],
            "text": sentence["text"],
            "prefix_tokens_checked": cut,
            "max_prefix_surprisal_error_bits": error,
            "token_sum_equals_word_sum": abs(token_sum - word_sum) < 1e-8,
        }
    )


def match_predictors(words, keys, word_rows):
    predictions = pd.DataFrame(word_rows)
    identity = pd.DataFrame(keys)
    base = words[["participant_id", "sentence_id", "word_id", "word"]].copy()
    sentence_key = ["participant_id", "sentence_id"]
    keyed_words = base.merge(identity, on=sentence_key, validate="many_to_one")
    predictors = predictions.drop(columns="word")
    mapped = keyed_words.merge(
        predictors,
        on=["language_key", "word_id"],
        how="left",
        validate="many_to_one",
    )
    word_key = [*sentence_key, "word_id"]
    assert not mapped.duplicated(word_key).any()
    return mapped, identity


def run(catalog_path, model_path, out):
    words, catalog, keys, failures = language_catalog(catalog_path)
    tokenizer, model = model_load(model_path)
    nparams = sum(x.numel() for x in model.parameters())
    assert nparams == 124439808, nparams
    token_rows = []
    word_rows = []
    checks = []
    valid = encode_sentences(catalog, tokenizer, model, failures)
    for start in range(0, len(valid), 12):
        batch = valid[start : start + 12]
        sequences = [encoded["input_ids"] for _, _, encoded, _ in batch]
        batch_bits = token_surprisals(model, sequences)
        for (key, sentence, encoded, token_word), bits in zip(batch, batch_bits):
            assert np.isfinite(bits).all() and (bits >= 0).all()
            add_tokens(token_rows, key, sentence, encoded, token_word, bits, tokenizer)
            add_words(word_rows, key, sentence, token_word, bits)
            if len(checks) < 6:
                check_prefix(checks, key, sentence, encoded, bits, word_rows, model)
        print(f"GPT-2 {min(start + 12, len(valid))}/{len(valid)} sentence representations")

    mapped, identity = match_predictors(words, keys, word_rows)
    save_results(out, mapped, token_rows, identity, checks, failures)


def save_rows(path, rows):
    data = pd.DataFrame(rows, dtype=object)
    data.to_csv(path, index=False, lineterminator="\r\n")


def save_results(out, words, tokens, keys, checks, failures):
    out.mkdir(parents=True, exist_ok=False)
    words.to_csv(out / "word_predictors.csv", index=False)
    keys.to_csv(out / "language_sentence_keys.csv", index=False)
    save_rows(out / "word_token_alignment.csv", tokens)
    content = json.dumps(checks, indent=2, ensure_ascii=False)
    (out / "language_prefix_checks.json").write_text(content + "\n")
    if failures:
        save_rows(out / "word_token_alignment_failures.csv", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=HERE.parent / "audit/alignment/full_generated/words_catalog.csv",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    run(args.catalog, args.model, args.out)


if __name__ == "__main__":
    main()
