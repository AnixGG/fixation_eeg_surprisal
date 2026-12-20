"""Read-only, bounded audit: metadata for all MAT files and five YAG NR trials.

Only audit artifacts outside data/ are written. No models, filtering, or bulk
EEG extraction are performed. All HDF5 dataset files are opened with mode='r'.
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

PUBLIC = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ZUCO2_INPUT_ROOT", PUBLIC / "data/local")).resolve()
OUT = Path(__file__).with_name("generated")


def empty(obj):
    return isinstance(obj, h5py.Dataset) and bool(obj.attrs.get("MATLAB_empty", 0))


def obj_at(file, group, field, index):
    return file[group[field][index, 0]]


def numeric(obj):
    if empty(obj):
        return np.array([])
    return np.asarray(obj[()]).reshape(-1)


def text(obj):
    if empty(obj) or obj.attrs.get("MATLAB_class") != b"char":
        return None
    data = np.asarray(obj[()], dtype="<u2")
    return data.tobytes().decode("utf-16le")


def describe(file, obj, depth=0):
    if isinstance(obj, h5py.Group):
        return {key: describe(file, obj[key], depth + 1) for key in obj}
    result = {
        "shape_h5py": list(obj.shape),
        "dtype": str(obj.dtype),
        "matlab_class": str(obj.attrs.get("MATLAB_class")),
        "matlab_empty": empty(obj),
        "attribute_names": list(obj.attrs),
    }
    if h5py.check_dtype(ref=obj.dtype) and obj.size and depth < 4:
        ref = obj[tuple(0 for _ in obj.shape)]
        if ref:
            result["first_reference_target"] = describe(file, file[ref], depth + 1)
    return result


def inventory(paths):
    records = []
    for path in paths:
        with h5py.File(path, "r") as file:
            sent = file["sentenceData"]
            raw_refs = sent["rawData"][()].reshape(-1)
            et_refs = sent["rawET"][()].reshape(-1)
            matrices = 0
            missing = 0
            scalar_nan = 0
            matched_et_shape = 0
            shapes = Counter()
            dtypes = Counter()
            for raw_ref, et_ref in zip(raw_refs, et_refs):
                raw = file[raw_ref]
                if empty(raw) or raw.size == 1:
                    missing += 1
                    if not empty(raw) and raw.size == 1:
                        scalar_nan += bool(np.isnan(raw[()]).all())
                elif len(raw.shape) == 2 and raw.shape[1] == 105:
                    matrices += 1
                    shapes[str(raw.shape[1])] += 1
                    dtypes[str(raw.dtype)] += 1
                    matched_et_shape += file[et_ref].shape == (raw.shape[0], 2)
                else:
                    raise AssertionError((str(path), raw.name, raw.shape))
            record = {
                "file": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "participant": path.stem.removeprefix("results").split("_")[0],
                "subset": path.parent.name,
                "sentence_slots": len(raw_refs),
                "eeg_matrices": matrices,
                "missing_eeg_slots": missing,
                "scalar_nan_missing": scalar_nan,
                "matched_et_shape": matched_et_shape,
                "eeg_channel_counts": dict(shapes),
                "eeg_dtypes": dict(dtypes),
                "root_keys": list(file),
                "root_attribute_names": list(file.attrs),
                "sentence_fields": list(sent),
            }
            if "sentID" in sent:
                values = []
                for ref in sent["sentID"][()].reshape(-1):
                    value = numeric(file[ref])
                    if len(value) == 1 and np.isfinite(value[0]):
                        values.append(float(value[0]))
                record["sentID_summary"] = {
                    "finite": len(values),
                    "unique": len(set(values)),
                    "minimum": min(values),
                    "maximum": max(values),
                }
            records.append(record)
    return records


def canonical_texts():
    texts = {}
    for task in ["NR", "TSR"]:
        with h5py.File(ROOT / "data/train" / f"resultsYAG_{task}.mat", "r") as file:
            texts[task] = [text(file[ref]) for ref in file["sentenceData/content"][()].reshape(-1)]
    return {
        "NR_slots": len(texts["NR"]),
        "TSR_slots": len(texts["TSR"]),
        "NR_unique_exact_texts": len(set(texts["NR"])),
        "TSR_unique_exact_texts": len(set(texts["TSR"])),
        "shared_exact_texts": len(set(texts["NR"]) & set(texts["TSR"])),
        "total_unique_exact_texts": len(set(texts["NR"] + texts["TSR"])),
    }


def word_fixations(file, words, fixation_table, saccade_table, clock, eeg):
    all_durations = numeric(fixation_table["duration"])
    saccade_durations = numeric(saccade_table["duration"])
    saccade_amplitudes = numeric(saccade_table["amplitude"])
    retained_indices = np.flatnonzero(all_durations >= 50)
    events = []
    word_covariates = []
    for word_idx in range(words["rawET"].shape[0]):
        content = obj_at(file, words, "content", word_idx)
        word_text = text(content)
        et_cells = obj_at(file, words, "rawET", word_idx)
        eeg_cells = obj_at(file, words, "rawEEG", word_idx)
        amplitudes = numeric(obj_at(file, words, "inSacc_amp", word_idx))
        fix_positions = numeric(obj_at(file, words, "fixPositions", word_idx))
        nfix = numeric(obj_at(file, words, "nFixations", word_idx))
        word_covariates.append(
            {
                "word_position_1based": word_idx + 1,
                "word": word_text,
                "nFixations": nfix.tolist(),
                "incoming_amplitudes": amplitudes.tolist(),
            }
        )
        if not h5py.check_dtype(ref=et_cells.dtype):
            continue
        for fix_idx, ref in enumerate(et_cells[()].reshape(-1)):
            fixation_et = file[ref]
            if empty(fixation_et) or len(fixation_et.shape) != 2 or fixation_et.shape[1] != 4:
                continue
            start_ms = float(fixation_et[0, 0])
            stop_ms = float(fixation_et[-1, 0])
            time_errors = np.abs(clock - start_ms)
            onset_idx = int(np.argmin(time_errors))
            fixation_eeg = file[eeg_cells[fix_idx, 0]]
            event = {
                "word": word_text,
                "word_position_1based": word_idx + 1,
                "word_length_with_punctuation": len(word_text),
                "within_word_fixation_1based": fix_idx + 1,
                "stored_fixPosition": float(fix_positions[fix_idx]),
                "onset_clock_ms": start_ms,
                "last_sample_clock_ms": stop_ms,
                "onset_relative_to_sentence_ms": start_ms - float(clock[0]),
                "onset_row_0based": onset_idx,
                "onset_match_error_ms": float(clock[onset_idx] - start_ms),
                "duration_last_minus_first_ms": stop_ms - start_ms,
                "fixation_et_shape": list(fixation_et.shape),
                "fixation_eeg_shape": list(fixation_eeg.shape),
                "nominal_duration_ms": (fixation_et.shape[0] - 1) * 2,
                "window_300_500_in_sentence_bounds": onset_idx + 250 < eeg.shape[0],
            }
            filtered_index = int(fix_positions[fix_idx]) - 1
            original_index = int(retained_indices[filtered_index])
            event["original_allFixations_index_0based_under_100ms_rule"] = original_index
            event["duration_matches_100ms_filtered_fixPosition_mapping"] = bool(
                all_durations[original_index] == fixation_et.shape[0] - 1
            )
            if len(saccade_amplitudes) == len(all_durations):
                event["candidate_incoming_saccade_amplitude"] = float(
                    saccade_amplitudes[original_index]
                )
            if original_index:
                prev_duration = all_durations[original_index - 1]
                event["previous_original_fixation_nominal_duration_ms"] = float(prev_duration * 2)
            if original_index + 1 < min(len(all_durations), len(saccade_durations)):
                curr_duration = all_durations[original_index]
                next_saccade = saccade_durations[original_index + 1]
                gap_ms = 2 * (curr_duration + next_saccade)
                event["next_original_onset_delta_ms_under_duration_reconstruction"] = float(gap_ms)
            events.append(event)
    return events, word_covariates, all_durations, saccade_durations


def fixation_gaps(events, all_durations, saccade_durations):
    events.sort(key=lambda item: item["onset_clock_ms"])
    gaps = np.diff([event["onset_clock_ms"] for event in events])
    for i, event in enumerate(events):
        if i:
            event["previous_stored_fixation_duration_ms"] = events[i - 1][
                "duration_last_minus_first_ms"
            ]
        if i + 1 < len(events):
            event["next_stored_fixation_onset_delta_ms"] = float(gaps[i])
            curr_idx = event["original_allFixations_index_0based_under_100ms_rule"]
            next_idx = events[i + 1]["original_allFixations_index_0based_under_100ms_rule"]
            if len(saccade_durations) == len(all_durations):
                fixation_time = all_durations[curr_idx:next_idx].sum()
                saccade_time = saccade_durations[curr_idx + 1 : next_idx + 1].sum()
                predicted = 2 * (fixation_time + saccade_time)
                event["timing_reconstruction_error_to_next_stored_ms"] = float(predicted - gaps[i])
    return gaps


def check_window(file, sent, trials):
    first = next(
        event for event in trials[0]["timed_word_fixations"] if event["word_position_1based"] == 1
    )
    row = first["onset_row_0based"]
    eeg = obj_at(file, sent, "rawData", 0)
    window = eeg[row + 150 : row + 251, :]
    valid_channels = np.isfinite(window).all(axis=0)
    finite_channels = np.flatnonzero(valid_channels)
    anonymous_columns = finite_channels[:3]
    selected_eeg = window[:, anonymous_columns]
    word_idx = first["word_position_1based"] - 1
    word_covariates = trials[0]["word_covariates"][word_idx]
    diagnostic = {
        "participant": "YAG",
        "task": "NR",
        "sentence_index_1based": 1,
        "sentence": trials[0]["sentence"],
        **first,
        "window_shape": list(window.shape),
        "sampling_rate_hz": 500,
        "window_sample_offsets_inclusive": [150, 250],
        "window_rows_0based_inclusive": [row + 150, row + 250],
        "fully_finite_channel_columns_1based": (finite_channels + 1).tolist(),
        "anonymous_diagnostic_columns_1based": (anonymous_columns + 1).tolist(),
        "anonymous_column_means_native_units": selected_eeg.mean(axis=0).tolist(),
        "anonymous_three_column_mean_native_units": float(selected_eeg.mean()),
        "named_Cz_CPz_Pz_mean": None,
        "named_ROI_blocker": "No local channel labels/order or chanlocs verified; anonymous columns are not anatomical labels",
        "baseline_correction": "none; numerical extraction check only",
        "word_level_inSacc_amp_native_units": word_covariates["incoming_amplitudes"],
        "saccade_mapping_warning": "Do not join allSaccades to allFixations by row: naive duration reconstruction fails in this sample",
    }
    words = obj_at(file, sent, "word", 0)
    fix_idx = first["within_word_fixation_1based"] - 1
    eeg_cells = obj_at(file, words, "rawEEG", word_idx)
    local = file[eeg_cells[fix_idx, 0]][()]
    parent = eeg[row : row + len(local), :]
    joint = np.isfinite(local) & np.isfinite(parent)
    same_values = np.array_equal(local[joint], parent[joint])
    diagnostic["word_eeg_matches_sentence_eeg_on_joint_finite_samples"] = bool(same_values)
    diagnostic["word_eeg_joint_finite_values"] = int(joint.sum())
    diagnostic["word_eeg_nan_count"] = int(np.isnan(local).sum())
    diagnostic["corresponding_sentence_eeg_nan_count"] = int(np.isnan(parent).sum())
    return diagnostic


def sample():
    trials = []
    all_gaps = []
    with h5py.File(ROOT / "data/train/resultsYAG_NR.mat", "r") as file:
        sentences = file["sentenceData"]
        for sentence_idx in range(5):
            eeg = obj_at(file, sentences, "rawData", sentence_idx)
            et = obj_at(file, sentences, "rawET", sentence_idx)
            words = obj_at(file, sentences, "word", sentence_idx)
            fixation_table = obj_at(file, sentences, "allFixations", sentence_idx)
            saccade_table = obj_at(file, sentences, "allSaccades", sentence_idx)
            clock = et[:, 0].astype(float)
            events, word_covariates, all_durations, saccade_durations = word_fixations(
                file, words, fixation_table, saccade_table, clock, eeg
            )
            gaps = fixation_gaps(events, all_durations, saccade_durations)
            all_gaps.extend(gaps.tolist())
            clock_steps = np.diff(clock)
            trials.append(
                {
                    "sentence_index_1based": sentence_idx + 1,
                    "sentence": text(obj_at(file, sentences, "content", sentence_idx)),
                    "sentence_eeg_shape_h5py": list(eeg.shape),
                    "sentence_et_shape_h5py": list(et.shape),
                    "clock_median_step_ms": float(np.median(clock_steps)),
                    "clock_min_step_ms": float(np.min(clock_steps)),
                    "clock_max_step_ms": float(np.max(clock_steps)),
                    "allFixations_duration_stored": all_durations.tolist(),
                    "allSaccades_duration_stored": saccade_durations.tolist(),
                    "word_covariates": word_covariates,
                    "timed_word_fixations": events,
                    "adjacent_stored_pairs": len(gaps),
                    "next_stored_before_500_ms": int(np.sum(gaps < 500)),
                }
            )

        diagnostic = check_window(file, sentences, trials)
    gaps = np.asarray(all_gaps)
    return {
        "participant": "YAG",
        "task": "NR",
        "trials_checked": 5,
        "trials": trials,
        "diagnostic_example": diagnostic,
        "overlap": {
            "definition": "Adjacent available word.rawET fixation onsets, within sentence; not all original fixations",
            "timed_fixations": sum(len(trial["timed_word_fixations"]) for trial in trials),
            "pairs": len(gaps),
            "before_300_ms": int(np.sum(gaps < 300)),
            "before_500_ms": int(np.sum(gaps < 500)),
            "percent_before_500_ms": float(100 * np.mean(gaps < 500)),
            "median_onset_delta_ms": float(np.median(gaps)),
            "minimum_onset_delta_ms": float(np.min(gaps)),
            "maximum_onset_delta_ms": float(np.max(gaps)),
        },
    }


def save_evidence(out, evidence):
    out.mkdir(parents=True, exist_ok=True)
    content = json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)
    (out / "evidence.json").write_text(content)


def source_info(paths):
    result = {}
    for path in paths:
        stat = path.stat()
        result[str(path.relative_to(ROOT))] = [stat.st_size, stat.st_mtime_ns]
    return result


def input_files(train_only):
    subsets = ["train"] if train_only else ["train", "test"]
    paths = []
    for subset in subsets:
        folder = ROOT / "data" / subset
        paths.extend(folder.glob("*.mat"))
    paths.sort()
    expected = json.loads((PUBLIC / "data/train_files.json").read_text())
    if not train_only:
        manifest = PUBLIC / "data/zuco_test_manifest.json"
        test_files = json.loads(manifest.read_text())
        expected.extend(test_files["files"])
    required = set()
    for entry in expected:
        name = entry["name"]
        subset = "train" if "_NR." in name or "_TSR." in name else "test"
        required.add((subset, name))
    found = {(p.parent.name, p.name) for p in paths}
    if found != required:
        missing = sorted(required - found)
        unexpected = sorted(found - required)
        raise ValueError(f"Input file set differs: missing={missing}, unexpected={unexpected}")
    return paths, subsets


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--train-only", action="store_true", help="Audit train when benchmark test is unavailable"
    )
    args = parser.parse_args()
    OUT = args.out.resolve()
    if (
        OUT == ROOT
        or OUT.is_relative_to(ROOT / "data")
        or OUT.is_relative_to(ROOT / "data.nemar.org")
    ):
        raise ValueError("Choose an output outside the source data")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {OUT}")
    started = time.monotonic()
    paths, subsets = input_files(args.train_only)
    before = source_info(paths)
    records = inventory(paths)
    schemas = {}
    examples = ["data/train/resultsYAG_NR.mat"]
    if not args.train_only:
        examples.append("data/test/resultsXAH.mat")
    for name in examples:
        with h5py.File(ROOT / name, "r") as file:
            sentences = file["sentenceData"]
            schemas[name] = {}
            for key in sentences:
                obj = obj_at(file, sentences, key, 0)
                schemas[name][key] = describe(file, obj)
    evidence = {
        "subsets": subsets,
        "scope": "Selected-file metadata only; five YAG NR sentences for timings; one waveform window",
        "inventory": records,
        "canonical_text_counts": canonical_texts(),
        "representative_nested_schemas": schemas,
        "sample": sample(),
    }
    after = source_info(paths)
    assert before == after, "Dataset size or modification time changed during audit"
    evidence["dataset_size_and_mtime_unchanged"] = True
    evidence["source_file_size_and_mtime_ns"] = before
    evidence["runtime_seconds"] = time.monotonic() - started
    save_evidence(OUT, evidence)
    print(
        json.dumps(
            {
                "files": len(records),
                "eeg_matrices": sum(record["eeg_matrices"] for record in records),
                "missing_eeg_slots": sum(record["missing_eeg_slots"] for record in records),
                "texts": evidence["canonical_text_counts"],
                "overlap": evidence["sample"]["overlap"],
                "example": evidence["sample"]["diagnostic_example"],
                "runtime_seconds": evidence["runtime_seconds"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
