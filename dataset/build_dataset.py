import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = ["participant_id", "sentence_id", "word_id"]
EVENT_KEY = ["observation_id", "run_id", *KEY]


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected checksum for {path.name}")


def read_cohort(path):
    cohort = pd.read_csv(path).sort_values("observation_id")
    reference = json.loads((ROOT / "eeg/reproduction.json").read_text())
    hashes = reference["exact_replay_sha256"]
    ids = "\n".join(cohort.observation_id)
    if hashlib.sha256(ids.encode()).hexdigest() != hashes["cohort_ids"]:
        raise ValueError("EEG observation IDs differ from the reference")
    amplitudes = cohort.scalp90_uv.to_numpy("<f8").tobytes()
    if hashlib.sha256(amplitudes).hexdigest() != hashes["primary_amplitudes_float64_le"]:
        raise ValueError("EEG amplitudes differ from the reference")
    if cohort.duplicated(KEY).any():
        raise ValueError("Multiple retained fixations for one word")
    return cohort[EVENT_KEY + ["scalp90_uv"]]


def read_fixations(path):
    reference = json.loads((ROOT / "eeg/reproduction.json").read_text())
    check_file(path, reference["input_alignment_sha256"])
    columns = KEY + [
        "run_id",
        "matlab_fixation_id",
        "nemar_fixation_id",
        "condition",
        "within_word_fixation",
        "word",
        "sentence_text",
        "fixation_onset",
        "fixation_duration",
        "previous_fixation_duration",
        "incoming_saccade_amplitude",
        "next_fixation_onset",
    ]
    events = pd.read_csv(path, usecols=columns, keep_default_na=False)
    first = events.condition.eq("NR") & events.within_word_fixation.eq(1)
    events = events.loc[first].drop(columns=["condition", "within_word_fixation"])
    return events.rename(
        columns={
            "matlab_fixation_id": "observation_id",
            "fixation_duration": "current_fixation_duration",
        }
    )


def read_words(path):
    hashes = ROOT / "language/tables.sha256"
    for line in hashes.read_text().splitlines():
        digest, name = line.split()
        if name == "word_predictors.csv":
            check_file(path, digest)
            break
    else:
        raise ValueError("Missing word predictor checksum")

    columns = KEY + ["word", "word_length", "word_position", "surprisal", "log_frequency"]
    return pd.read_csv(path, usecols=columns, keep_default_na=False)


def add_previous_word(data, words):
    previous = words.drop(columns="word_position").copy()
    previous["previous_word_id"] = previous.word_id
    previous["word_id"] += 1
    previous = previous.rename(
        columns={
            "word": "previous_word_text",
            "surprisal": "previous_word_surprisal",
            "log_frequency": "previous_word_log_frequency",
            "word_length": "previous_word_length",
        }
    )
    data = data.merge(previous, on=KEY, how="left", validate="one_to_one")
    available = data.previous_word_id.notna()
    if not available.equals(data.word_id.gt(1)):
        raise ValueError("Unexpected gap in the previous word catalogue")
    data["previous_word_id"] = data.previous_word_id.astype("Int64")
    data["previous_word_length"] = data.previous_word_length.astype("Int64")
    data["previous_word_available"] = available
    data["previous_word_missing_reason"] = np.where(
        available, "available", "first_word_of_sentence"
    )
    return data


def build_dataset(cohort, events, words):
    data = cohort.merge(events, on=EVENT_KEY, how="left", validate="one_to_one")
    if data.nemar_fixation_id.isna().any() or data.nemar_fixation_id.duplicated().any():
        raise ValueError("Missing or repeated NEMAR fixation")
    data = data.merge(words, on=KEY, how="left", validate="one_to_one", suffixes=("", "_catalog"))
    if not data.word.eq(data.word_catalog).all():
        raise ValueError("Missing or inconsistent word in predictor table")
    data = data.drop(columns="word_catalog")
    data["next_fixation_delta_s"] = data.next_fixation_onset - data.fixation_onset
    data["long_fixation"] = data.current_fixation_duration >= 0.45
    data = add_previous_word(data, words)
    return data.sort_values("observation_id").reset_index(drop=True)


def save_dataset(data, out):
    out.mkdir(parents=True, exist_ok=False)
    data.to_csv(out / "analysis_dataset.csv", index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Join retained EEG observations to fixations and words."
    )
    parser.add_argument("--cohort", type=Path, default=ROOT / "eeg/generated/cohort.csv")
    parser.add_argument(
        "--matches",
        type=Path,
        default=ROOT / "audit/alignment/full_generated/matched_fixations.csv",
    )
    parser.add_argument(
        "--words", type=Path, default=ROOT / "language/generated/word_predictors.csv"
    )
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    cohort = read_cohort(args.cohort)
    events = read_fixations(args.matches)
    words = read_words(args.words)
    data = build_dataset(cohort, events, words)
    save_dataset(data, args.out)
    print(f"{len(data)} observations from {data.participant_id.nunique()} participants")


if __name__ == "__main__":
    main()
