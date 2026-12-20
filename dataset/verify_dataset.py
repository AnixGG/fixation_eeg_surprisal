import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def check_rows(data):
    for key in [
        "observation_id",
        "nemar_fixation_id",
        ["participant_id", "sentence_id", "word_id"],
    ]:
        if data.duplicated(key).any():
            raise ValueError(f"Duplicate key: {key}")

    previous = [
        "previous_word_id",
        "previous_word_text",
        "previous_word_surprisal",
        "previous_word_log_frequency",
        "previous_word_length",
    ]
    required = data.drop(columns=previous)
    missing = required.isna().any()
    if missing.any():
        raise ValueError("Missing EEG, word or fixation data")

    first = data["word_id"] == 1
    first_words = data.loc[first, previous]
    other_words = data.loc[~first, previous]
    if first_words.notna().any().any():
        raise ValueError("First word has a predecessor")
    if other_words.isna().any().any():
        raise ValueError("Missing previous word")
    if not data["previous_word_available"].eq(~first).all():
        raise ValueError("Incorrect previous word flag")

    expected_ids = data.loc[~first, "word_id"] - 1
    if not other_words["previous_word_id"].eq(expected_ids).all():
        raise ValueError("Previous word IDs are out of sequence")

    numeric = required.select_dtypes(include="number")
    if not np.isfinite(numeric).all().all():
        raise ValueError("Non-finite measurement")
    invalid_current = data["current_fixation_duration"] <= 0
    invalid_previous = data["previous_fixation_duration"] <= 0
    if invalid_current.any() or invalid_previous.any():
        raise ValueError("Invalid fixation duration")
    if (data.incoming_saccade_amplitude < 0).any():
        raise ValueError("Negative saccade amplitude")
    delta = data.next_fixation_onset - data.fixation_onset
    if not np.allclose(delta, data.next_fixation_delta_s, rtol=0, atol=1e-12):
        raise ValueError("Inconsistent next fixation interval")


def summarize(data, path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    ids = "\n".join(sorted(data.observation_id))
    return {
        "observations": len(data),
        "participants": data.participant_id.nunique(),
        "sentence_ids": data.sentence_id.nunique(),
        "distinct_texts": data.sentence_text.nunique(),
        "previous_word_available": int(data.previous_word_available.sum()),
        "first_words": int(data.word_id.eq(1).sum()),
        "duration_ge_450_ms": int(data.current_fixation_duration.ge(0.45).sum()),
        "sorted_observation_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "analysis_dataset_sha256": digest,
    }


def participant_counts(data):
    participants = data.groupby("participant_id")
    counts = participants.agg(
        observations=("observation_id", "size"),
        sentence_ids=("sentence_id", "nunique"),
        distinct_texts=("sentence_text", "nunique"),
        previous_word_available=("previous_word_available", "sum"),
        duration_ge_450_ms=("long_fixation", "sum"),
    )
    return counts.reset_index()


def main():
    parser = argparse.ArgumentParser(
        description="Check the fixation table against the archived cohort."
    )
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    path = args.out / "analysis_dataset.csv"
    data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    check_rows(data)
    expected = json.loads((HERE / "summary.json").read_text())
    actual = summarize(data, path)
    for name, value in expected.items():
        if actual[name] != value:
            raise ValueError(f"{name}: expected {value}, got {actual[name]}")
    counts = pd.read_csv(HERE / "participants.csv")
    actual_counts = participant_counts(data)
    pd.testing.assert_frame_equal(actual_counts, counts)
    print(f"Verified {len(data)} observations from {len(counts)} participants")


if __name__ == "__main__":
    main()
