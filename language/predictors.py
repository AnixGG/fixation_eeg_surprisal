"""Local GPT-2 word surprisals with strict character/token alignment."""

import os, unicodedata, argparse, hashlib, csv, json
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import wordfreq

HERE = Path(__file__).resolve().parent


def normalize_text(text):
    return unicodedata.normalize("NFC", text)


def frequency_form(word):
    word = unicodedata.normalize("NFKC", word).casefold()
    a = 0
    b = len(word)
    while a < b and unicodedata.category(word[a]).startswith("P"):
        a += 1
    while b > a and unicodedata.category(word[b - 1]).startswith("P"):
        b -= 1
    return word[a:b]


def word_spans(text, words):
    """Exact ZuCo lexical spans, with leading whitespace owned by the next word."""
    spans = []
    cursor = 0
    for word in words:
        begin = cursor
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not word or not text.startswith(word, cursor):
            raise ValueError(
                f"word mismatch at{cursor}: {word!r}, text={text[cursor : cursor + 40]!r}"
            )
        end = cursor + len(word)
        spans.append((begin, end, cursor))
        cursor = end
    if text[cursor:].strip():
        raise ValueError("unassigned sentence suffix: " + repr(text[cursor:]))
    return spans


def token_word_map(offsets, spans):
    owners = []
    for start, end in offsets:
        possible = [
            i
            for i, (lo, hi, lex) in enumerate(spans)
            if lo <= start and end <= hi and end > start
        ]
        if len(possible) != 1:
            raise ValueError(f"ambiguous/unassigned token span{(start, end)}")
        owners.append(possible[0])
    if set(owners) != set(range(len(spans))):
        raise ValueError("word without a token")
    return owners


def language_catalog(path):
    words = pd.read_csv(path, keep_default_na=False)
    catalog = {}
    keys = []
    bad = []
    for (p, sid), g in words.groupby(["participant_id", "sentence_id"], sort=True):
        g = g.sort_values("word_id")
        text = normalize_text(str(g.iloc[0].sentence_text))
        ww = [normalize_text(str(x)) for x in g.word]
        key = hashlib.sha256(
            json.dumps([text, ww], ensure_ascii=False).encode()
        ).hexdigest()
        keys.append({"participant_id": p, "sentence_id": sid, "language_key": key})
        if key not in catalog:
            try:
                spans = word_spans(text, ww)
                state = "exact"
            except ValueError as exc:
                spans = []
                state = str(exc)
                bad.append(
                    {
                        "language_key": key,
                        "example_participant": p,
                        "sentence_id": sid,
                        "reason": state,
                    }
                )
            catalog[key] = {
                "text": text,
                "words": ww,
                "spans": spans,
                "status": state,
                "example_participant": p,
                "sentence_id": sid,
            }
    return words, catalog, keys, bad


def model_load(path):
    info = json.loads((HERE / "model.json").read_text())
    for entry in info["files"]:
        with (path / entry["file"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected GPT-2 file: {entry['file']}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .to("cpu")
        .eval()
    )
    assert (
        model.config.n_layer == 12
        and model.config.n_embd == 768
        and model.config.n_head == 12
    )
    torch.manual_seed(20261019)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return tok, model


def token_surprisals(model, sequences):
    width = max(map(len, sequences)) + 1
    ids = torch.full((len(sequences), width), 50256, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq) + 1] = torch.tensor([50256] + seq)
        mask[i, : len(seq) + 1] = 1
    with torch.inference_mode():
        logits = (
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            .logits[:, :-1]
            .float()
        )
        lp = torch.log_softmax(logits, dim=-1)
        target = ids[:, 1:]
        bits = (
            (-lp.gather(-1, target.unsqueeze(-1)).squeeze(-1) / np.log(2)).cpu().numpy()
        )
    return [bits[i, : len(seq)].astype(float) for i, seq in enumerate(sequences)]


def run(catalog_path, model_path, out):
    words, catalog, keys, bad = language_catalog(catalog_path)
    tok, model = model_load(model_path)
    nparams = sum(x.numel() for x in model.parameters())
    assert nparams == 124439808, nparams
    valid = []
    tokens_rows = []
    word_rows = []
    checks = []
    for key, s in catalog.items():
        if s["status"] != "exact":
            continue
        enc = tok(s["text"], add_special_tokens=False, return_offsets_mapping=True)
        try:
            if len(enc["input_ids"]) + 1 > model.config.n_positions:
                raise ValueError(
                    "context length would exceed1024; no truncation allowed"
                )
            owners = token_word_map(enc["offset_mapping"], s["spans"])
        except ValueError as exc:
            bad.append(
                {
                    "language_key": key,
                    "sentence_id": s["sentence_id"],
                    "reason": str(exc),
                }
            )
            continue
        assert (
            tok.decode(enc["input_ids"], clean_up_tokenization_spaces=False)
            == s["text"]
        ), key
        valid.append((key, s, enc, owners))
    for a in range(0, len(valid), 12):
        batch = valid[a : a + 12]
        surps = token_surprisals(model, [v[2]["input_ids"] for v in batch])
        for (key, s, enc, owners), bits in zip(batch, surps):
            assert np.isfinite(bits).all() and (bits >= 0).all()
            for ti, (token_id, span, owner, bits0) in enumerate(
                zip(enc["input_ids"], enc["offset_mapping"], owners, bits)
            ):
                tokens_rows.append(
                    {
                        "language_key": key,
                        "example_sentence_id": s["sentence_id"],
                        "word_id": owner + 1,
                        "word": s["words"][owner],
                        "token_index": ti,
                        "token_id": token_id,
                        "token_string": tok.convert_ids_to_tokens(token_id),
                        "char_start": span[0],
                        "char_end": span[1],
                        "token_surprisal_bits": bits0,
                        "prefix_token_count_including_BOS": ti + 1,
                        "alignment_status": "exact",
                    }
                )
            for wi, word in enumerate(s["words"]):
                z = [i for i, o in enumerate(owners) if o == wi]
                norm = frequency_form(word)
                freq = (
                    wordfreq.word_frequency(norm, "en", wordlist="large", minimum=0)
                    if norm
                    else 0.0
                )
                zipf = (
                    wordfreq.zipf_frequency(norm, "en", wordlist="large", minimum=0)
                    if norm
                    else 0.0
                )
                word_rows.append(
                    {
                        "language_key": key,
                        "word_id": wi + 1,
                        "word": word,
                        "word_position": wi + 1,
                        "surprisal": float(np.sum(bits[z])),
                        "token_count": len(z),
                        "log_frequency": zipf,
                        "frequency_per_token": freq,
                        "frequency_zero": freq == 0,
                        "frequency_normalized_word": norm,
                        "word_length": len(word),
                        "word_length_lexical": len(norm),
                        "alignment_status": "exact",
                    }
                )
            if len(checks) < 6:
                cut = max(1, len(enc["input_ids"]) // 2)
                prefix = token_surprisals(model, [enc["input_ids"][:cut]])[0]
                err = float(np.max(abs(prefix - bits[:cut])))
                assert err < 1e-4, (key, err)
                checks.append(
                    {
                        "language_key": key,
                        "sentence_id": s["sentence_id"],
                        "text": s["text"],
                        "prefix_tokens_checked": cut,
                        "max_prefix_surprisal_error_bits": err,
                        "token_sum_equals_word_sum": abs(
                            float(np.sum(bits))
                            - sum(r["surprisal"] for r in word_rows[-len(s["words"]) :])
                        )
                        < 1e-8,
                    }
                )
        print(f"GPT-2 {min(a + 12, len(valid))}/{len(valid)} sentence representations")
    predictions = pd.DataFrame(word_rows)
    identity = pd.DataFrame(keys)
    base = words[["participant_id", "sentence_id", "word_id", "word"]].copy()
    mapped = base.merge(
        identity, on=["participant_id", "sentence_id"], validate="many_to_one"
    ).merge(
        predictions.drop(columns="word"),
        on=["language_key", "word_id"],
        how="left",
        validate="many_to_one",
    )
    assert not mapped.duplicated(["participant_id", "sentence_id", "word_id"]).any()
    save_results(out, mapped, tokens_rows, identity, checks, bad)


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_results(out, words, tokens, keys, checks, failures):
    out.mkdir(parents=True, exist_ok=False)
    words.to_csv(out / "word_predictors.csv", index=False)
    keys.to_csv(out / "language_sentence_keys.csv", index=False)
    save_rows(out / "word_token_alignment.csv", tokens)
    (out / "language_prefix_checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False) + "\n"
    )
    if failures:
        save_rows(out / "word_token_alignment_failures.csv", failures)


if __name__ == "__main__":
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
