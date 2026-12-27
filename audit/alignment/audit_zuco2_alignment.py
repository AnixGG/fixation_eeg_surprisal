"""Read-only, bounded ZuCo2 MATLAB-NEMAR event alignment audit.

Run: python3 audit/alignment/audit_zuco2_alignment.py
No EEG signal values are accessed. Scope and units are recorded in the generated evidence.
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PUBLIC = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ZUCO2_INPUT_ROOT", PUBLIC / "data/local")).resolve()
DATA = ROOT / "data.nemar.org/nm000279/v1.0.0"
OUT = Path(__file__).with_name("pilot_generated")
TOL = {"time_ms": 4.0, "duration_ms": 4.0, "gaze_px": 2.0}
SOURCES = {}


def track(p, hash_file=True):
    key = rel(p)
    if key in SOURCES:
        return
    st = p.stat()
    SOURCES[key] = {
        "bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if hash_file else None,
    }


def empty(o):
    return isinstance(o, h5py.Dataset) and bool(o.attrs.get("MATLAB_empty", 0))


def nums(o):
    if empty(o):
        return np.array([])
    return np.asarray(o[()]).ravel()


def txt(o):
    if not isinstance(o, h5py.Dataset) or empty(o) or o.attrs.get("MATLAB_class") != b"char":
        return None
    data = np.asarray(o[()], dtype="<u2")
    return data.tobytes().decode("utf-16le")


def ref(f, g, field, i):
    return f[g[field][i, 0]]


def scalar(o):
    values = nums(o)
    if len(values) != 1 or not np.isfinite(values[0]):
        return None
    return float(values[0])


def finite(v):
    try:
        value = float(v)
        return value if np.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def table(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")


def read_words(path):
    words = table(path)
    keys = ["sentence_id", "word_id"]
    words[keys] = words[keys].astype(int)
    words = words.drop_duplicates(keys, keep="last")
    indexed_words = words.set_index(keys)
    return indexed_words[["word", "nfixations"]].to_dict("index")


def rel(p):
    return str(p.absolute().relative_to(ROOT))


def read_raw_et(event, samples, sentence_id, word_idx, fix_idx):
    event["rawET_path"] = (
        f"sentenceData/word[{sentence_id - 1},0] -> rawET[{word_idx},0] -> "
        f"cell[{fix_idx},0] (dereference at arrows)"
    )
    event["rawET_hdf5_object_address"] = int(h5py.h5o.get_info(samples.id).addr)
    event["rawET_shape"] = list(samples.shape)
    if empty(samples) or samples.ndim != 2 or samples.shape[1] != 4 or len(samples) < 2:
        return

    values = np.asarray(samples[()], dtype=float)
    raw_bytes = values.astype("<f8").tobytes()
    event["rawET_values_sha256_float64_le"] = hashlib.sha256(raw_bytes).hexdigest()
    times_ms = values[:, 0]
    if not np.isfinite(times_ms).all() or not np.all(np.diff(times_ms) > 0):
        return

    gaze_x, gaze_y, pupil = np.nanmean(values[:-1, 1:], axis=0)
    event.update(
        start_ms=float(times_ms[0]),
        stop_ms=float(times_ms[-1]),
        duration_ms=float(times_ms[-1] - times_ms[0]),
        n_samples=len(values),
        gaze_x=finite(gaze_x),
        gaze_y=finite(gaze_y),
        pupil=finite(pupil),
        nominal_span_ms=(len(values) - 1) * 2,
        status="UNMATCHED",
        reason="not_yet_aligned",
    )


def add_fixation_values(event, retained, durations, gaze_x, gaze_y):
    fix_position = event["matlab_fixPosition"]
    if fix_position is None or not fix_position.is_integer():
        return
    if not 0 < fix_position <= len(retained):
        return
    i = int(retained[int(fix_position) - 1])
    event["allFixations_index_0based_hypothesis"] = i
    event["allFixations_duration_samples"] = finite(durations[i])
    event["allFixations_duration_agrees"] = bool(event.get("n_samples", -1) - 1 == durations[i])
    event["corrected_gaze_x"] = finite(gaze_x[i]) if i < len(gaze_x) else None
    event["corrected_gaze_y"] = finite(gaze_y[i]) if i < len(gaze_y) else None


def mat_sent(f, participant, condition, si):
    sentences = f["sentenceData"]
    words = ref(f, sentences, "word", si - 1)
    result = {
        "participant": participant,
        "condition": condition,
        "sentence_id": si,
        "text": txt(ref(f, sentences, "content", si - 1)),
        "events": [],
        "words": [],
    }
    if not isinstance(words, h5py.Group):
        result["missing_sentence"] = True
        return result
    bounds = ref(f, sentences, "wordbounds", si - 1)
    word_bounds = np.asarray(bounds[()]) if not empty(bounds) else None
    fixations = ref(f, sentences, "allFixations", si - 1)
    if isinstance(fixations, h5py.Group):
        durations = nums(fixations["duration"])
        gaze_x = nums(fixations["x"])
        gaze_y = nums(fixations["y"])
    else:
        durations = gaze_x = gaze_y = np.array([])
    retained = np.flatnonzero(durations >= 50)
    for word_idx in range(words["content"].shape[0]):
        word = txt(ref(f, words, "content", word_idx))
        nfix = scalar(ref(f, words, "nFixations", word_idx))
        positions = nums(ref(f, words, "fixPositions", word_idx))
        amplitudes = nums(ref(f, words, "inSacc_amp", word_idx)).tolist()
        saccade_durations = nums(ref(f, words, "inSacc_duration", word_idx)).tolist()
        cells = ref(f, words, "rawET", word_idx)
        word_rec = {
            "word_id": word_idx + 1,
            "word": word,
            "nfix": nfix,
            "incoming_amplitudes": amplitudes,
        }
        result["words"].append(word_rec)
        refs = cells[()].ravel() if h5py.check_dtype(ref=cells.dtype) and not empty(cells) else []
        count = max(len(refs), int(nfix or 0))
        single_amp = amplitudes[0] if nfix == 1 and len(amplitudes) == 1 else None
        single_duration = None
        if nfix == 1 and len(saccade_durations) == 1:
            single_duration = saccade_durations[0]
        for fix_idx in range(count):
            fix_position = finite(positions[fix_idx]) if fix_idx < len(positions) else None
            bounds = None
            if word_bounds is not None and word_bounds.ndim == 2 and word_bounds.shape[0] == 4:
                bounds = word_bounds[:, word_idx].tolist()
            event = {
                "participant_id": participant,
                "condition": condition,
                "sentence_id": si,
                "word_id": word_idx + 1,
                "word": word,
                "word_length": len(word) if word else None,
                "word_count": words["content"].shape[0],
                "within_word_fixation": fix_idx + 1,
                "matlab_fixation_id": f"{participant}/{condition}/s{si}/w{word_idx + 1}/f{fix_idx + 1}",
                "source_file_matlab": rel(Path(f.filename)),
                "word_hdf5_path": f"sentenceData/word[{si - 1},0] -> reference",
                "matlab_fixPosition": fix_position,
                "matlab_word_nfix": nfix,
                "matlab_incoming_amplitudes": amplitudes,
                "matlab_single_fix_incoming_amp": single_amp,
                "matlab_single_fix_incoming_duration_samples": single_duration,
                "wordbounds": bounds,
                "status": "INVALID",
                "reason": "missing_or_invalid_rawET",
            }
            if fix_idx < len(refs) and refs[fix_idx]:
                read_raw_et(event, f[refs[fix_idx]], si, word_idx, fix_idx)
            add_fixation_values(event, retained, durations, gaze_x, gaze_y)
            result["events"].append(event)
    valid = [event for event in result["events"] if "start_ms" in event]
    valid.sort(key=lambda event: event["start_ms"])
    for i, event in enumerate(valid):
        event["previous_stored_onset_ms"] = valid[i - 1]["start_ms"] if i else None
        event["next_stored_onset_ms"] = valid[i + 1]["start_ms"] if i + 1 < len(valid) else None
    return result


def trigger_intervals(events):
    intervals = []
    open_trigger = None
    for event in events:
        if event["type"] in ("trigger_10", "trigger_12"):
            open_trigger = event
        elif event["type"] in ("trigger_11", "trigger_13") and open_trigger:
            expected = "trigger_11" if open_trigger["type"] == "trigger_10" else "trigger_13"
            if event["type"] == expected:
                intervals.append(
                    {
                        "start": open_trigger["onset"],
                        "end": event["onset"],
                        "start_row": open_trigger["row"],
                        "end_row": event["row"],
                        "start_type": open_trigger["type"],
                        "end_type": event["type"],
                    }
                )
            open_trigger = None
    return intervals


def read_events(path):
    data = table(path)
    numbers = data.drop(columns=["trial_type", "value"])
    for column in numbers:
        numbers[column] = numbers[column].map(finite)
    numbers["end"] = numbers["onset"] + numbers["duration"]
    numbers.insert(0, "type", data["trial_type"])
    numbers.insert(0, "source", rel(path))
    numbers.insert(0, "row", data.index + 2)
    values = numbers.astype(object)
    events = values.where(numbers.notna(), None)
    return events.to_dict("records")


def link_fixations(events):
    fixations = [event for event in events if event["type"] == "fixation"]
    fixations.sort(key=lambda event: event["onset"])
    saccades = [event for event in events if event["type"] == "saccade"]
    saccades.sort(key=lambda event: event["end"])
    saccade_ends = np.array([x["end"] for x in saccades])
    for i, event in enumerate(fixations):
        event["fix_index"] = i
        event["previous"] = fixations[i - 1] if i else None
        event["next"] = fixations[i + 1] if i + 1 < len(fixations) else None
        latest_end = event["onset"] + 1e-9
        saccade_idx = np.searchsorted(saccade_ends, latest_end, side="right") - 1
        event["incoming"] = None
        if saccade_idx >= 0:
            gap = event["onset"] - saccades[saccade_idx]["end"]
            if 0 <= gap <= 0.00400001:
                event["incoming"] = saccades[saccade_idx]
    return fixations


def load_run(participant, condition, run):
    path = (
        DATA
        / f"sub-{participant}/eeg/sub-{participant}_task-{condition.lower()}_run-{run}_events.tsv"
    )
    track(path)
    events = read_events(path)
    fixations = link_fixations(events)
    intervals = trigger_intervals(events)
    features = []
    for event in fixations:
        features.append(
            [event["duration"] * 1000, event["gaze_x"] or np.nan, event["gaze_y"] or np.nan]
        )
    return {
        "participant": participant,
        "condition": condition,
        "run": run,
        "path": path,
        "events": events,
        "fixes": fixations,
        "intervals": intervals,
        "features": np.array(features),
    }


def feature_candidates(e, run, duration=4.0, gaze=2.0):
    if e["status"] == "INVALID" or e["gaze_x"] is None or e["gaze_y"] is None:
        return []
    candidates = []
    features = run["features"]
    duration_error = e["duration_ms"] - (features[:, 0] + 2)
    dx = e["gaze_x"] - features[:, 1]
    dy = e["gaze_y"] - features[:, 2]
    gaze_error = np.hypot(dx, dy)
    duration_ok = np.abs(duration_error) <= duration + 1e-8
    gaze_ok = gaze_error <= gaze + 1e-8
    for j in np.flatnonzero(duration_ok & gaze_ok):
        fixation = run["fixes"][j]
        candidates.append(
            {
                "nemar": fixation,
                "duration_error_ms": float(duration_error[j]),
                "gaze_error_px": float(gaze_error[j]),
                "offset_ms": e["start_ms"] - 1000 * fixation["onset"],
            }
        )
    return candidates


def unique_pairs(pairs, candidate, tol):
    near = []
    for event, match in pairs:
        if abs(match["offset_ms"] - candidate["offset_ms"]) <= tol:
            near.append((event, match))

    counts = Counter(event["matlab_fixation_id"] for event, _ in near)
    unique = []
    for event, match in near:
        if counts[event["matlab_fixation_id"]] == 1:
            unique.append((event, match))
    return unique


def offset_clusters(sentence, runs, tol=4.0):
    groups = []
    seen = set()
    for run in runs:
        pairs = []
        for event in sentence["events"]:
            for candidate in feature_candidates(event, run):
                pairs.append((event, candidate))

        for _, candidate in pairs:
            unique = unique_pairs(pairs, candidate, tol)
            if not unique:
                continue
            unique.sort(key=lambda pair: pair[0]["start_ms"])
            ids = tuple(match["nemar"]["row"] for _, match in unique)
            if len(set(ids)) != len(ids):
                continue
            onsets = [match["nemar"]["onset"] for _, match in unique]
            if any(curr <= prev for prev, curr in zip(onsets, onsets[1:])):
                continue
            key = (run["run"], ids)
            if key in seen:
                continue
            seen.add(key)
            offsets = [match["offset_ms"] for _, match in unique]
            word_ids = {event["word_id"] for event, _ in unique}
            groups.append(
                {
                    "key": key,
                    "run": run["run"],
                    "count": len(unique),
                    "words": len(word_ids),
                    "span_ms": unique[-1][0]["start_ms"] - unique[0][0]["start_ms"],
                    "offset_ms": float(np.median(offsets)),
                    "offset_range_ms": float(np.ptp(offsets)),
                    "pairs": unique,
                }
            )
    return sorted(groups, key=lambda group: -group["count"])


def basic_n(n):
    if n is None:
        return None
    return {
        k: n.get(k)
        for k in [
            "row",
            "type",
            "onset",
            "duration",
            "end",
            "gaze_x",
            "gaze_y",
            "pupil_size",
            "sacc_amplitude",
            "sacc_peakvel",
            "sacc_endx",
            "sacc_endy",
            "source",
        ]
    }


def candidate_record(c, offset):
    return {
        **basic_n(c["nemar"]),
        "time_error_ms": c["offset_ms"] - offset,
        "duration_error_ms": c["duration_error_ms"],
        "gaze_error_px": c["gaze_error_px"],
    }


def stats(values):
    data = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(data):
        return {"n": 0}
    return {
        "n": len(data),
        "min": float(data.min()),
        "median": float(np.median(data)),
        "p95": float(np.quantile(data, 0.95)),
        "max": float(data.max()),
        "mean": float(data.mean()),
    }


def cluster_summary(g):
    return {k: v for k, v in g.items() if k not in ["pairs", "key"]}


def competing_groups(groups):
    best = groups[0]
    rivals = []
    for group in groups[1:]:
        offset_diff = abs(group["offset_ms"] - best["offset_ms"])
        if group["run"] != best["run"] or offset_diff > 8:
            rivals.append(group)
    return rivals


def has_sequence(group):
    if group is None:
        return False
    return group["count"] >= 6 and group["words"] >= 3 and group["span_ms"] >= 1000


def supports_clock(group, run_id, rival_count):
    if not has_sequence(group) or group["run"] != run_id:
        return False
    return rival_count < group["count"] / 2


def calibrate(sentences, runs, target_run):
    anchors = []
    diagnostics = []
    for sentence in sentences:
        groups = offset_clusters(sentence, runs)
        if not groups:
            diagnostics.append(
                {"sentence_id": sentence["sentence_id"], "accepted": False, "reason": "no_anchors"}
            )
            continue
        best = groups[0]
        rivals = competing_groups(groups)
        rival_count = rivals[0]["count"] if rivals else 0
        supported = supports_clock(best, target_run, rival_count)
        diagnostics.append(
            {
                "sentence_id": sentence["sentence_id"],
                "accepted": supported,
                "best": cluster_summary(best),
                "strongest_competing_island_count": rival_count,
                "competing_islands": [cluster_summary(g) for g in rivals[:3]],
            }
        )
        if supported:
            anchors.extend(best["pairs"])
    offsets = [check["best"]["offset_ms"] for check in diagnostics if check["accepted"]]
    offset = float(np.median(offsets)) if offsets else None
    residuals = []
    if offset is not None:
        for _, candidate in anchors:
            residuals.append(candidate["offset_ms"] - offset)

    starts = [event["start_ms"] for event, _ in anchors]
    span = float(np.ptp(starts)) if starts else 0
    max_error = max((abs(error) for error in residuals), default=np.inf)
    accepted = (
        len(offsets) == len(sentences)
        and len(offsets) >= 3
        and span >= 60000
        and max_error <= TOL["time_ms"]
    )
    return {
        "accepted": accepted,
        "constant_offset_ms": offset,
        "equation": "NEMAR_ms = MATLAB_ms - constant_offset_ms",
        "n_anchors": len(anchors),
        "anchor_span_ms": span,
        "residual_ms": stats(residuals),
        "sentence_offsets_ms": offsets,
        "calibration_sentences": diagnostics,
        "drift": "No drift correction fitted; constant clock accepted only within fixed 4 ms residual bound.",
    }


def read_stimuli(path, hz):
    markers = []
    if not path.exists():
        return markers

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("Mk") or "=" not in line:
            continue
        values = line.split("=", 1)[1]
        row = values.split(",")
        if row[0] != "Stimulus":
            continue
        code = row[1].removeprefix("S").strip()
        sample = int(row[2]) - 1
        markers.append(("S " + code, sample / hz))
    return markers


def check_trigger_clock(run, vmrk_path, hz, info):
    markers = read_stimuli(vmrk_path, hz)
    triggers = []
    for event in run["events"]:
        if event["type"].startswith("trigger_"):
            triggers.append((event["type"], event["onset"]))

    info["marker_trigger_count"] = len(markers)
    info["events_trigger_count"] = len(triggers)
    pairs = Counter()
    errors_ms = []
    for marker, trigger in zip(markers, triggers):
        marker_code, marker_time = marker
        trigger_code, trigger_time = trigger
        pairs[marker_code, trigger_code] += 1
        errors_ms.append(abs(marker_time - trigger_time) * 1000)

    forward = defaultdict(set)
    reverse = defaultdict(set)
    for marker, trigger in pairs:
        forward[marker].add(trigger)
        reverse[trigger].add(marker)
    mapping = []
    for (marker, trigger), count in pairs.items():
        mapping.append({"brainvision": marker, "events": trigger, "count": count})

    same_count = len(markers) == len(triggers)
    unique_triggers = all(len(codes) == 1 for codes in forward.values())
    unique_markers = all(len(codes) == 1 for codes in reverse.values())
    bijective = same_count and unique_triggers and unique_markers
    max_error = max(errors_ms, default=None)
    info["marker_code_mapping_by_time_order"] = mapping
    info["marker_codes_bijective"] = bijective
    info["marker_max_time_error_ms"] = max_error
    info["EEG_clock_verified"] = bijective and max_error is not None and max_error < 1e-6


def header_info(run, manifest):
    base = str(run["path"]).removesuffix("_events.tsv")
    header_path = Path(base + "_eeg.vhdr")
    if not header_path.exists():
        return {"complete": False, "reason": "missing_header"}
    track(header_path)
    content = header_path.read_text(encoding="utf-8-sig")
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(content[content.index("[Common Infos]") :])
    common = parser["Common Infos"]
    channel_count = int(common["NumberOfChannels"])
    hz = 1e6 / float(common["SamplingInterval"])
    bin_path = header_path.parent / common["DataFile"]
    vmrk_path = header_path.parent / common["MarkerFile"]
    files = [header_path, bin_path, vmrk_path]
    complete = True
    for path in files:
        if not path.exists():
            complete = False
            continue
        name = str(path.relative_to(DATA))
        if path.stat().st_size != manifest.get(name, -1):
            complete = False
        track(path, path.suffix != ".eeg")

    frame_bytes = channel_count * 4
    frames = 0
    whole_frames = False
    if bin_path.exists():
        size = bin_path.stat().st_size
        frames = size // frame_bytes
        whole_frames = size % frame_bytes == 0
    info = {
        "complete": complete,
        "header": rel(header_path),
        "binary": rel(bin_path),
        "marker": rel(vmrk_path),
        "sampling_rate_hz": hz,
        "channels": channel_count,
        "orientation": common["DataOrientation"],
        "format": parser["Binary Infos"]["BinaryFormat"],
        "sample_frames": frames,
        "frame_bytes": frame_bytes,
        "last_sample_s": (frames - 1) / hz,
        "size_multiple_of_frame": whole_frames,
    }
    info["complete"] &= (
        info["size_multiple_of_frame"]
        and info["orientation"] == "MULTIPLEXED"
        and info["format"] == "IEEE_FLOAT_32"
    )
    check_trigger_clock(run, vmrk_path, hz, info)
    return info


def add_match(event, candidate, clock, word_lookup, interval, require_chain):
    fixation = candidate["nemar"]
    event.update(
        status="MATCHED",
        reason="unique_clock_duration_gaze_candidate",
        nemar=basic_n(fixation),
        nemar_previous=basic_n(fixation["previous"]),
        nemar_next=basic_n(fixation["next"]),
        nemar_incoming=basic_n(fixation["incoming"]),
        time_error_ms=candidate["offset_ms"] - clock["constant_offset_ms"],
        duration_error_ms=candidate["duration_error_ms"],
        gaze_error_px=candidate["gaze_error_px"],
        pupil_error=(event["pupil"] - fixation["pupil_size"])
        if event["pupil"] is not None and fixation["pupil_size"] is not None
        else None,
    )
    saccade = fixation["incoming"]
    amp = event["matlab_single_fix_incoming_amp"]
    event["incoming_amp_error_deg"] = None
    if saccade is not None and amp is not None and saccade["sacc_amplitude"] is not None:
        event["incoming_amp_error_deg"] = amp - saccade["sacc_amplitude"]
    word = (
        word_lookup.get((event["sentence_id"], event["word_id"]))
        if word_lookup is not None
        else None
    )
    event["word_text_agrees_with_reading_measures"] = (
        word is not None and word["word"] == event["word"]
    )
    event["nfix_agrees_with_reading_measures"] = (
        word is not None and finite(word["nfixations"]) == event["matlab_word_nfix"]
    )
    event["in_expected_trigger_interval"] = (
        interval is not None and interval["start"] <= fixation["onset"] < interval["end"]
    )
    if require_chain and (
        not event["word_text_agrees_with_reading_measures"]
        or not event["in_expected_trigger_interval"]
    ):
        event.update(status="AMBIGUOUS", reason="word_metadata_or_presentation_order_contradiction")


def check_sequence(output):
    proposed = [event for event in output if event["status"] == "MATCHED"]
    rows = Counter(event["nemar"]["row"] for event in proposed)
    conflicts = set()
    for event in proposed:
        row = event["nemar"]["row"]
        if rows[row] > 1:
            conflicts.add(event["matlab_fixation_id"])

    proposed.sort(key=lambda event: event["start_ms"])
    for prev, curr in zip(proposed, proposed[1:]):
        if curr["nemar"]["onset"] <= prev["nemar"]["onset"]:
            conflicts.update([prev["matlab_fixation_id"], curr["matlab_fixation_id"]])
    for event in output:
        if event["matlab_fixation_id"] in conflicts:
            event.update(status="AMBIGUOUS", reason="one_to_one_or_order_conflict")
    confirmed = [event for event in output if event["status"] == "MATCHED"]
    starts = [event["start_ms"] for event in confirmed]
    span_ms = max(starts, default=0) - min(starts, default=0)
    word_ids = {event["word_id"] for event in confirmed}
    sufficient = len(confirmed) >= 4 and len(word_ids) >= 3 and span_ms >= 1000
    for event in output:
        if event["status"] == "MATCHED" and not sufficient:
            event.update(status="AMBIGUOUS", reason="insufficient_sequence_support")


def align(sentence, run, clock, tol=TOL, word_lookup=None, interval=None, require_chain=True):
    output = []
    for original in sentence["events"]:
        event = dict(original)
        event["run_id"] = run["run"]
        event["split"] = sentence.get("split", "control")
        event["candidates"] = []
        if event["status"] == "INVALID":
            output.append(event)
            continue
        if not clock["accepted"]:
            has_rival = any(
                check.get("strongest_competing_island_count", 0) >= 6
                for check in clock.get("calibration_sentences", [])
            )
            event.update(
                status="AMBIGUOUS" if has_rival else "UNMATCHED",
                reason="clock_calibration_not_accepted",
            )
            output.append(event)
            continue
        offset = clock["constant_offset_ms"]
        candidates = feature_candidates(event, run, tol["duration_ms"], tol["gaze_px"])
        matches = []
        for candidate in candidates:
            time_error = candidate["offset_ms"] - offset
            if abs(time_error) <= tol["time_ms"] + 1e-8:
                matches.append(candidate)
                event["candidates"].append(candidate_record(candidate, offset))
        if not matches:
            event.update(
                status="UNMATCHED", reason="no_candidate_within_fixed_clock_duration_gaze_bounds"
            )
        elif len(matches) > 1:
            event.update(status="AMBIGUOUS", reason="multiple_candidates")
        else:
            match = matches[0]
            add_match(event, match, clock, word_lookup, interval, require_chain)
        output.append(event)
    check_sequence(output)
    return output


def validation_row(rows, participant, condition, run, sentence_id, split, test, **extra):
    matched = [r for r in rows if r["status"] == "MATCHED"]
    counts = Counter(r["status"] for r in rows)
    ordered = sorted(matched, key=lambda r: r["start_ms"])
    gaps = []
    violations = 0
    for prev, curr in zip(ordered, ordered[1:]):
        prev_onset = prev["nemar"]["onset"]
        curr_onset = curr["nemar"]["onset"]
        if curr_onset <= prev_onset:
            violations += 1
        matlab_gap_ms = curr["start_ms"] - prev["start_ms"]
        gaps.append(1000 * (curr_onset - prev_onset) - matlab_gap_ms)
    return {
        "participant_id": participant,
        "condition": condition,
        "run_id": run,
        "sentence_id": sentence_id,
        "split": split,
        "test": test,
        "total": len(rows),
        **{k: counts[k] for k in ["MATCHED", "AMBIGUOUS", "UNMATCHED", "INVALID"]},
        "max_abs_time_error_ms": max([abs(e["time_error_ms"]) for e in matched], default=None),
        "max_abs_adjacent_interval_error_ms": max([abs(x) for x in gaps], default=None),
        "order_violations": violations,
        "max_gaze_error_px": max([e["gaze_error_px"] for e in matched], default=None),
        **extra,
    }


def confirmed_csv(e, block):
    fixation = e["nemar"]
    prev_fix = e["nemar_previous"]
    next_fix = e["nemar_next"]
    saccade = e["nemar_incoming"]
    eeg = block["eeg"]
    frequency = eeg["sampling_rate_hz"]
    fractional_sample = fixation["onset"] * frequency
    sample = int(np.floor(fractional_sample + 0.5))
    sample_error_ms = (sample / frequency - fixation["onset"]) * 1000

    fields = [
        "participant_id",
        "condition",
        "run_id",
        "sentence_id",
        "word_id",
        "word",
        "word_length",
        "matlab_fixation_id",
    ]
    identifiers = {field: e.get(field) for field in fields}
    run = f"{e['participant_id']}/{e['condition']}/run{e['run_id']}"
    return {
        **identifiers,
        "nemar_fixation_id": f"{run}/events_row{fixation['row']}",
        "fixation_onset": fixation["onset"],
        "fixation_duration": fixation["duration"],
        "previous_fixation_duration": prev_fix["duration"] if prev_fix else None,
        "incoming_saccade_amplitude": saccade["sacc_amplitude"] if saccade else None,
        "next_fixation_onset": next_fix["onset"] if next_fix else None,
        "match_status": e["status"],
        "matching_error": e["time_error_ms"],
        "matching_evidence": "unique_fixed_clock+duration+raw_gaze;ordered_multievent_sequence;reading_measures_text;trigger_order;vmrk_clock;complete_EEG_bytes",
        "source_file_matlab": e["source_file_matlab"],
        "source_file_nemar": fixation["source"],
        "split": e["split"],
        "matlab_onset_ms": e["start_ms"],
        "matlab_span_ms": e["duration_ms"],
        "matlab_nominal_span_ms": e["nominal_span_ms"],
        "duration_error_after_plus2ms": e["duration_error_ms"],
        "gaze_error_px": e["gaze_error_px"],
        "pupil_error_native_units": e["pupil_error"],
        "incoming_amp_error_deg_single_fix_words": e["incoming_amp_error_deg"],
        "matlab_rawET_reference_chain": e["rawET_path"],
        "matlab_rawET_object_address": e["rawET_hdf5_object_address"],
        "matlab_rawET_values_sha256_float64_le": e["rawET_values_sha256_float64_le"],
        "within_word_fixation": e["within_word_fixation"],
        "matlab_fixPosition": e["matlab_fixPosition"],
        "nemar_event_row_including_header": fixation["row"],
        "previous_fixation_row": prev_fix["row"] if prev_fix else None,
        "next_fixation_row": next_fix["row"] if next_fix else None,
        "incoming_saccade_row": saccade["row"] if saccade else None,
        "incoming_saccade_onset_s": saccade["onset"] if saccade else None,
        "incoming_saccade_duration_s": saccade["duration"] if saccade else None,
        "next_onset_delta_s": next_fix["onset"] - fixation["onset"] if next_fix else None,
        "source_eeg_header": eeg["header"],
        "source_eeg_binary": eeg["binary"],
        "eeg_frequency_hz": eeg["sampling_rate_hz"],
        "eeg_sample_nearest_0based": sample,
        "eeg_onset_fractional_sample_0based": fractional_sample,
        "eeg_nearest_sample_error_ms": sample_error_ms,
        "eeg_frame_byte_offset": sample * eeg["frame_bytes"],
        "clock_offset_ms": block["clock"]["constant_offset_ms"],
    }


def json_cell(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return value


def write_csv(path, rows, fields=None, mode="x"):
    data = pd.DataFrame(rows, columns=fields, dtype=object)
    if not len(data.columns):
        raise ValueError(f"No columns for {path}")
    nested = [
        "candidates",
        "rawET_shape",
        "matlab_incoming_amplitudes",
        "missing_checked_word_fields",
    ]
    for column in data.columns.intersection(nested):
        data[column] = data[column].map(json_cell)
    data.to_csv(path, index=False, mode=mode, lineterminator="\r\n")


def rect_flags(e):
    bounds = e["wordbounds"]
    if bounds is None or e.get("gaze_x") is None:
        return None, None

    def inside(x, y):
        return bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]

    raw = inside(e["gaze_x"], e["gaze_y"])
    corrected = None
    if e.get("allFixations_duration_agrees") and e.get("corrected_gaze_x") is not None:
        corrected = inside(e["corrected_gaze_x"], e["corrected_gaze_y"])
    return raw, corrected


def block_key(event):
    return event["participant_id"], event["condition"], event["run_id"]


def matched_pairs(rows):
    pairs = []
    for row in rows:
        if row["status"] == "MATCHED":
            pairs.append((row["matlab_fixation_id"], row["nemar"]["row"]))
    return pairs


def read_block(participant, condition, run_id, runs, manifest, explored_yag_nr):
    run = runs[run_id - 1]
    first_id = 1 + sum(len(x["intervals"]) for x in runs[: run_id - 1])
    last_id = first_id + len(run["intervals"]) - 1
    middle = (first_id + last_id) // 2
    calibration_ids = sorted({first_id, middle, last_id})
    holdout = {
        first_id + 3,
        first_id + 4,
        first_id + 7,
        middle - 3,
        middle + 3,
        last_id - 2,
        last_id - 1,
    }
    holdout_ids = sorted(holdout - set(calibration_ids))
    final = {first_id + 11, first_id + 15, last_id - 4}
    final_ids = sorted(final - set(calibration_ids + holdout_ids))
    if participant == "YAG" and condition == "NR":
        holdout_ids = [i for i in holdout_ids if i not in explored_yag_nr]
    pilot_ids = [2, 3] if (participant, condition, run_id) == ("YAG", "NR", 1) else []
    mat_path = ROOT / f"data/train/results{participant}_{condition}.mat"
    track(mat_path, False)
    word_path = (
        DATA
        / f"derivatives/reading_measures/sub-{participant}/sub-{participant}_task-{condition.lower()}_desc-wordmeasures_beh.tsv"
    )
    track(word_path)
    words = read_words(word_path)
    selected_ids = sorted(set(calibration_ids + holdout_ids + final_ids + pilot_ids))
    with h5py.File(mat_path, "r") as f:
        sentences = [mat_sent(f, participant, condition, i) for i in selected_ids]
    for sentence in sentences:
        if sentence["sentence_id"] in calibration_ids:
            sentence["split"] = "calibration"
        elif sentence["sentence_id"] in pilot_ids:
            sentence["split"] = "pilot"
        elif sentence["sentence_id"] in final_ids:
            sentence["split"] = "final_holdout"
        else:
            sentence["split"] = "holdout"
    calibration = [s for s in sentences if s["split"] == "calibration"]
    clock = calibrate(calibration, runs, run_id)
    eeg = header_info(run, manifest)
    block = {
        "participant": participant,
        "condition": condition,
        "run": run_id,
        "sentence_range_from_trigger_order": [first_id, last_id],
        "calibration_ids": calibration_ids,
        "holdout_ids": holdout_ids,
        "final_holdout_ids": final_ids,
        "pilot_ids": pilot_ids,
        "clock": clock,
        "eeg": eeg,
        "trigger_counts_all_runs": [len(x["intervals"]) for x in runs],
    }
    return block, words, sentences


def audit_blocks(get_runs, manifest):
    blocks = []
    all_rows = []
    validation = []
    selected_sentences = []
    specs = []
    for participant in ["YAG", "YDG", "YIS"]:
        for run_id in [1, 4]:
            specs.append((participant, "NR", run_id))
    specs.append(("YAG", "TSR", 1))
    explored_yag_nr = {1, 2, 3, 25, 49, 51, 75, 100, 152, 175, 201}
    for participant, condition, run_id in specs:
        runs = get_runs(participant, condition)
        run = runs[run_id - 1]
        block, words, sentences = read_block(
            participant, condition, run_id, runs, manifest, explored_yag_nr
        )
        blocks.append(block)
        first_id = block["sentence_range_from_trigger_order"][0]
        clock = block["clock"]
        eeg = block["eeg"]
        print(
            f"{participant}/{condition}/run{run_id}: calibration accepted={clock['accepted']}, offset={clock['constant_offset_ms']}",
            flush=True,
        )
        for sentence in sentences:
            sentence_id = sentence["sentence_id"]
            interval = run["intervals"][sentence_id - first_id]
            sentence["run"] = run_id
            sentence["interval"] = interval
            selected_sentences.append(sentence)
            rows = align(sentence, run, clock, word_lookup=words, interval=interval)
            for event in rows:
                if event["status"] == "MATCHED":
                    in_eeg = event["nemar"]["onset"] <= eeg.get("last_sample_s", -1)
                    if not eeg.get("complete") or not eeg.get("EEG_clock_verified") or not in_eeg:
                        event.update(status="AMBIGUOUS", reason="EEG_chain_not_verified")
            all_rows.extend(rows)
            validation.append(
                validation_row(
                    rows, participant, condition, run_id, sentence_id, sentence["split"], "baseline"
                )
            )
            if sentence["split"] not in ["holdout", "final_holdout"]:
                continue
            baseline_ids = matched_pairs(rows)
            for name, tol in [
                ("tight", {"time_ms": 2.0, "duration_ms": 2.0, "gaze_px": 1.0}),
                ("wide", {"time_ms": 8.0, "duration_ms": 8.0, "gaze_px": 4.0}),
            ]:
                other = align(sentence, run, clock, tol, words, interval)
                changed = 0
                for pair in matched_pairs(other):
                    if pair not in baseline_ids:
                        changed += 1
                validation.append(
                    validation_row(
                        other,
                        participant,
                        condition,
                        run_id,
                        sentence_id,
                        sentence["split"],
                        "sensitivity_" + name,
                        new_or_changed_pairs=changed,
                        **tol,
                    )
                )
    return blocks, all_rows, validation, selected_sentences, explored_yag_nr


def negative_controls(selected_sentences, get_runs, validation):
    controls = []
    for sentence in selected_sentences:
        if sentence["split"] not in ["holdout", "final_holdout"]:
            continue
        other_participant = "YDG" if sentence["participant"] == "YAG" else "YAG"
        condition_id = sentence["condition"]
        wrong_run = sentence["run"]
        for name, participant, condition, run_id in [
            ("wrong_participant", other_participant, condition_id, wrong_run),
            (
                "wrong_run",
                sentence["participant"],
                sentence["condition"],
                2 if sentence["run"] != 2 else 3,
            ),
        ]:
            run = get_runs(participant, condition)[run_id - 1]
            groups = offset_clusters(sentence, [run])
            best = groups[0] if groups else None
            count = best["count"] if best else 0
            accepted = has_sequence(best)
            controls.append(
                {
                    "source_participant": sentence["participant"],
                    "source_condition": sentence["condition"],
                    "source_run": sentence["run"],
                    "sentence_id": sentence["sentence_id"],
                    "test": name,
                    "target_participant": participant,
                    "target_condition": condition,
                    "target_run": run_id,
                    "best_sequence_anchors": count,
                    "sequence_accepted": accepted,
                    "best": cluster_summary(best) if best else None,
                }
            )
            validation.append(
                {
                    "participant_id": sentence["participant"],
                    "condition": sentence["condition"],
                    "run_id": sentence["run"],
                    "sentence_id": sentence["sentence_id"],
                    "split": "negative_control",
                    "test": name,
                    "target_participant": participant,
                    "target_run": run_id,
                    "best_sequence_anchors": count,
                    "false_sequence_accepted": int(accepted),
                }
            )
    return controls


def check_matches(matches, blocks):
    keys = [(block_key(event), event["nemar"]["row"]) for event in matches]
    assert len(keys) == len(set(keys)), "Duplicate NEMAR assignments across selected sentences"
    blookup = {}
    for block in blocks:
        key = (block["participant"], block["condition"], block["run"])
        blookup[key] = block
        ordered = [event for event in matches if block_key(event) == key]
        ordered.sort(key=lambda event: event["start_ms"])
        for prev, curr in zip(ordered, ordered[1:]):
            assert prev["nemar"]["onset"] < curr["nemar"]["onset"], (
                "Global temporal order violation"
            )
    match_table = []
    for event in matches:
        block = blookup[block_key(event)]
        match_table.append(confirmed_csv(event, block))
    return blookup, match_table


def describe_array(obj):
    values = nums(obj)
    return {"shape": list(obj.shape), "first_values": values[:8].tolist()}


def inspect_example(all_rows, selected_sentences, get_runs, blookup, matches):
    henry = next(
        event
        for event in all_rows
        if (
            event["participant_id"],
            event["condition"],
            event["sentence_id"],
            event["word_id"],
            event["within_word_fixation"],
        )
        == ("YAG", "NR", 1, 1, 1)
    )
    sentence = next(
        s
        for s in selected_sentences
        if (s["participant"], s["condition"], s["sentence_id"]) == ("YAG", "NR", 1)
    )
    groups = offset_clusters(sentence, get_runs("YAG", "NR"))
    same_features = []
    offset_ms = blookup["YAG", "NR", 1]["clock"]["constant_offset_ms"]
    for run in get_runs("YAG", "NR"):
        for candidate in feature_candidates(henry, run):
            same_features.append({"run": run["run"], **candidate_record(candidate, offset_ms)})
    neighbor_rows = []
    for event in matches:
        key = event["participant_id"], event["condition"], event["sentence_id"]
        if key == ("YAG", "NR", 1):
            neighbor_rows.append(event)
    neighbor_rows.sort(key=lambda event: event["start_ms"])
    neighbor_rows = neighbor_rows[:12]
    with h5py.File(ROOT / "data/train/resultsYAG_NR.mat", "r") as f:
        s = f["sentenceData"]
        saccades = ref(f, s, "allSaccades", 0)
        fixations = ref(f, s, "allFixations", 0)
        nested = {}
        for key, obj in saccades.items():
            if isinstance(obj, h5py.Group):
                nested[key] = {"kind": "group", "fields": list(obj)}
            else:
                nested[key] = describe_array(obj)

        fixation_structure = {}
        for key, obj in fixations.items():
            fixation_structure[key] = describe_array(obj)
    fields = [
        "word",
        "word_id",
        "within_word_fixation",
        "start_ms",
        "duration_ms",
        "nemar",
        "time_error_ms",
        "gaze_error_px",
        "incoming_amp_error_deg",
    ]
    neighbors = []
    for event in neighbor_rows:
        neighbors.append({field: event.get(field) for field in fields})
    example = {
        "result": henry,
        "feature_only_candidates_across_all_seven_runs": same_features,
        "sentence_sequence_best": cluster_summary(groups[0]),
        "neighbor_sequence": neighbors,
    }
    schemas = {"allSaccades": nested, "allFixations": fixation_structure}
    return example, schemas


def check_coverage(blocks, get_runs, selected_sentences, matches):
    nemar_coverage = []
    all_unassigned_nemar_durations = []
    for block in blocks:
        participant, condition, run_id = block["participant"], block["condition"], block["run"]
        run = get_runs(participant, condition)[run_id - 1]
        key = participant, condition, run_id
        selected = []
        for sentence in selected_sentences:
            sentence_key = sentence["participant"], sentence["condition"], sentence["run"]
            if sentence_key == key:
                selected.append(sentence)

        fixations = []
        for fixation in run["fixes"]:
            for sentence in selected:
                interval = sentence["interval"]
                if interval["start"] <= fixation["onset"] < interval["end"]:
                    fixations.append(fixation)
                    break
        assigned = {event["nemar"]["row"] for event in matches if block_key(event) == key}
        unassigned = [fixation for fixation in fixations if fixation["row"] not in assigned]
        all_unassigned_nemar_durations.extend(
            fixation["duration"] * 1000 for fixation in unassigned
        )
        nemar_coverage.append(
            {
                "participant": participant,
                "condition": condition,
                "run": run_id,
                "all_fixations_in_selected_intervals": len(fixations),
                "matched": sum(fixation["row"] in assigned for fixation in fixations),
                "unassigned": len(unassigned),
                "unassigned_duration_below_98ms": sum(
                    fixation["duration"] < 0.098 - 1e-9 for fixation in unassigned
                ),
                "unassigned_duration_at_least_98ms": sum(
                    fixation["duration"] >= 0.098 - 1e-9 for fixation in unassigned
                ),
                "unassigned_duration_ms": stats(
                    [fixation["duration"] * 1000 for fixation in unassigned]
                ),
            }
        )
    return nemar_coverage, all_unassigned_nemar_durations


def check_sources():
    changes = []
    for name, before in SOURCES.items():
        p = ROOT / name
        st = p.stat()
        if st.st_size != before["bytes"] or st.st_mtime_ns != before["mtime_ns"]:
            changes.append(name)
        if (
            before["sha256"] is not None
            and hashlib.sha256(p.read_bytes()).hexdigest() != before["sha256"]
        ):
            changes.append(name)
    assert not changes, f"Input changed during audit: {changes}"
    return changes


def save_pilot(evidence, match_table, ambiguous, unmatched, validation):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    write_csv(OUT / "matches.csv", match_table)
    issue_fields = [
        "participant_id",
        "condition",
        "run_id",
        "sentence_id",
        "word_id",
        "word",
        "matlab_fixation_id",
        "status",
        "reason",
        "candidates",
        "source_file_matlab",
        "rawET_path",
        "rawET_shape",
    ]
    for filename, events in [("ambiguous.csv", ambiguous), ("unmatched.csv", unmatched)]:
        rows = []
        for event in events:
            rows.append({field: event.get(field) for field in issue_fields})
        write_csv(OUT / filename, rows, issue_fields)
    write_csv(OUT / "validation.csv", validation)


def selection_stats(all_rows):
    selection = {}
    for status in ["MATCHED", "UNMATCHED", "AMBIGUOUS", "INVALID"]:
        events = [event for event in all_rows if event["status"] == status]
        selection[status] = {
            "count": len(events),
            "duration_ms": stats([event.get("duration_ms") for event in events]),
            "word_position": stats([event["word_id"] for event in events]),
            "relative_word_position": stats(
                [event["word_id"] / event["word_count"] for event in events]
            ),
            "within_word_fixation": stats([event["within_word_fixation"] for event in events]),
            "first_fixation_count": sum(event["within_word_fixation"] == 1 for event in events),
            "duration_missing": sum("duration_ms" not in event for event in events),
        }
    return selection


def summarize(
    all_rows,
    matches,
    selected_sentences,
    controls,
    nemar_coverage,
    all_unassigned_nemar_durations,
    changes,
    blocks,
):
    holdout = [event for event in all_rows if event["split"] in ["holdout", "final_holdout"]]
    counts = {}
    holdout_counts = {}
    for status in ["MATCHED", "AMBIGUOUS", "UNMATCHED", "INVALID"]:
        counts[status] = sum(event["status"] == status for event in all_rows)
        holdout_counts[status] = sum(event["status"] == status for event in holdout)
    sentences = set()
    sentence_slots = set()
    words = set()
    word_slots = set()
    nominal_errors = []
    for event in matches:
        sentence = (event["condition"], event["sentence_id"])
        word = (*sentence, event["word_id"])
        sentences.add(sentence)
        sentence_slots.add((event["participant_id"], *sentence))
        words.add(word)
        word_slots.add((event["participant_id"], *word))
        duration_ms = event["nemar"]["duration"] * 1000 + 2
        nominal_errors.append(event["nominal_span_ms"] - duration_ms)

    final_holdout = [event for event in all_rows if event["split"] == "final_holdout"]
    final_counts = Counter(event["status"] for event in final_holdout)
    split_counts = Counter(sentence["split"] for sentence in selected_sentences)
    word_count = 0
    skipped = 0
    for sentence in selected_sentences:
        word_count += len(sentence["words"])
        for word in sentence["words"]:
            if word["nfix"] is None or word["nfix"] == 0:
                skipped += 1

    summary = {
        "total_fixation_slots": len(all_rows),
        "status_counts": counts,
        "holdout_status_counts": holdout_counts,
        "holdout_fixation_slots": len(holdout),
        "participants": sorted(set(event["participant_id"] for event in matches)),
        "final_holdout_status_counts": dict(final_counts),
        "split_sentence_counts": dict(split_counts),
        "participant_condition_runs": len(blocks),
        "selected_sentences": len(selected_sentences),
        "matched_sentences": len(sentence_slots),
        "canonical_sentence_keys": len(sentences),
        "matched_participant_word_slots": len(word_slots),
        "matched_canonical_sentence_word_keys": len(words),
        "matched_first_fixations": sum(event["within_word_fixation"] == 1 for event in matches),
        "all_word_slots_selected": word_count,
        "word_slots_not_fixated": skipped,
        "time_error_ms": stats([event["time_error_ms"] for event in matches]),
        "absolute_time_error_ms": stats([abs(event["time_error_ms"]) for event in matches]),
        "duration_error_after_plus2_ms": stats([event["duration_error_ms"] for event in matches]),
        "nominal_duration_error_after_plus2_ms": stats(nominal_errors),
        "nominal_duration_exact_plus2_count": sum(abs(error) < 1e-6 for error in nominal_errors),
        "gaze_error_px": stats([event["gaze_error_px"] for event in matches]),
        "pupil_error_native": stats([event["pupil_error"] for event in matches]),
        "single_fix_word_incoming_amp_error_deg": stats(
            [event["incoming_amp_error_deg"] for event in matches]
        ),
        "single_fix_word_amp_disagreements_over_001deg": sum(
            event["incoming_amp_error_deg"] is not None
            and abs(event["incoming_amp_error_deg"]) > 0.010001
            for event in matches
        ),
        "reading_measures_nfix_disagreements": sum(
            not event["nfix_agrees_with_reading_measures"] for event in matches
        ),
        "previous_fixation_available": sum(
            event["nemar_previous"] is not None for event in matches
        ),
        "incoming_saccade_available": sum(event["nemar_incoming"] is not None for event in matches),
        "next_fixation_available": sum(event["nemar_next"] is not None for event in matches),
        "raw_gaze_outside_wordbounds": sum(
            event["raw_gaze_inside_wordbounds"] is False for event in matches
        ),
        "corrected_gaze_outside_wordbounds": sum(
            event["corrected_gaze_inside_wordbounds"] is False for event in matches
        ),
        "corrected_gaze_unavailable": sum(
            event["corrected_gaze_inside_wordbounds"] is None for event in matches
        ),
        "allFixations_duration_mapping_disagreements": sum(
            event.get("allFixations_duration_agrees") is False
            for event in all_rows
            if "n_samples" in event
        ),
        "negative_controls": len(controls),
        "false_sequences_in_controls": sum(control["sequence_accepted"] for control in controls),
        "maximum_control_sequence_anchors": max(
            control["best_sequence_anchors"] for control in controls
        ),
        "all_selected_nemar_fixations": sum(
            d["all_fixations_in_selected_intervals"] for d in nemar_coverage
        ),
        "all_selected_nemar_unassigned": sum(d["unassigned"] for d in nemar_coverage),
        "all_selected_nemar_unassigned_below_98ms": sum(
            d["unassigned_duration_below_98ms"] for d in nemar_coverage
        ),
        "all_selected_nemar_unassigned_duration_ms": stats(all_unassigned_nemar_durations),
        "matched_nemar_duration_ms": stats(
            [event["nemar"]["duration"] * 1000 for event in matches]
        ),
        "input_changes": changes,
    }
    return summary


def summarize_blocks(blocks, all_rows):
    participant_summary = []
    for block in blocks:
        key = block["participant"], block["condition"], block["run"]
        events = [event for event in all_rows if block_key(event) == key]
        participant_summary.append(
            {
                "participant": block["participant"],
                "condition": block["condition"],
                "run": block["run"],
                "sentences": len(set(event["sentence_id"] for event in events)),
                "total": len(events),
                **dict(Counter(event["status"] for event in events)),
            }
        )
    return participant_summary


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="New directory; existing output files are never overwritten.",
    )
    args = parser.parse_args()
    OUT = args.out.resolve()
    if OUT == ROOT or OUT.is_relative_to(ROOT / "data") or OUT.is_relative_to(DATA):
        raise ValueError("Output must be separate from input data and previous audits")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Choose a new --out directory: {OUT}")
    started = time.monotonic()
    manifest_path = PUBLIC / "data/nemar_manifest.json"
    files = json.loads(manifest_path.read_text())
    manifest = {file["path"]: file["size"] for file in files}
    run_cache = {}

    def get_runs(participant, condition):
        if (participant, condition) not in run_cache:
            run_cache[participant, condition] = [
                load_run(participant, condition, run_id) for run_id in range(1, 8)
            ]
        return run_cache[participant, condition]

    blocks, all_rows, validation, selected_sentences, explored_yag_nr = audit_blocks(
        get_runs, manifest
    )
    controls = negative_controls(selected_sentences, get_runs, validation)
    matches = [event for event in all_rows if event["status"] == "MATCHED"]
    block_lookup, match_table = check_matches(matches, blocks)
    unmatched = [event for event in all_rows if event["status"] in ["UNMATCHED", "INVALID"]]
    ambiguous = [event for event in all_rows if event["status"] == "AMBIGUOUS"]
    selection = selection_stats(all_rows)
    example, schemas = inspect_example(
        all_rows, selected_sentences, get_runs, block_lookup, matches
    )
    for event in matches:
        event["raw_gaze_inside_wordbounds"], event["corrected_gaze_inside_wordbounds"] = rect_flags(
            event
        )
    nemar_coverage, all_unassigned_nemar_durations = check_coverage(
        blocks, get_runs, selected_sentences, matches
    )
    changes = check_sources()
    summary = summarize(
        all_rows,
        matches,
        selected_sentences,
        controls,
        nemar_coverage,
        all_unassigned_nemar_durations,
        changes,
        blocks,
    )
    participant_summary = summarize_blocks(blocks, all_rows)
    evidence = {
        "scope": "Bounded ET alignment only; no EEG amplitudes, linguistic predictors, or scientific models calculated",
        "protocol": {
            "baseline_tolerances": TOL,
            "duration_convention_ms": 2,
            "gaze_summary": "mean of rawET columns x,y excluding last endpoint",
            "calibration_anchor_minimum": 6,
            "calibration_word_minimum": 3,
            "calibration_span_min_ms": 1000,
            "calibration_rival_max_fraction_exclusive": 0.5,
            "calibration_sentence_count": 3,
            "block_anchor_span_min_ms": 60000,
            "validation_sequence_minimum": 4,
            "validation_word_minimum": 3,
            "validation_span_min_ms": 1000,
            "no_optimization": "Unique candidates only; no dynamic-programming cost function or forced assignments.",
            "exploratory_YAG_NR_sentences": sorted(explored_yag_nr),
            "sampling": "Each selected block: first/middle/last calibration; fixed relative sentence offsets for holdout. YAG exploratory sentences excluded from holdout.",
        },
        "summary": summary,
        "participant_summary": participant_summary,
        "blocks": blocks,
        "selection_bias_descriptive": selection,
        "nemar_coverage": nemar_coverage,
        "validation": validation,
        "negative_controls": controls,
        "henry": example,
        "schema_examples": schemas,
        "event_details": all_rows,
        "sources": SOURCES,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": time.monotonic() - started,
        "units": {
            "fixation_onset": "NEMAR seconds from run EEG start",
            "fixation_duration": "NEMAR seconds, end minus start",
            "previous_fixation_duration": "NEMAR seconds; previous in full fixation stream, including short events",
            "incoming_saccade_amplitude": "NEMAR degrees; immediate preceding saccade ending 0-4 ms before fixation",
            "next_fixation_onset": "NEMAR seconds, next in full run fixation stream",
            "matching_error": "MATLAB_ms minus clock offset minus NEMAR_ms",
            "matlab_span_ms": "last time minus first time in rawET, milliseconds",
            "word_id": "1-based MATLAB word array index, text-checked against reading_measures",
            "sentence_id": "1-based MATLAB sentence slot, text/order checked; not an event field",
            "missing": "empty CSV cell / JSON null, never zero replacement",
        },
    }
    assert all(row["match_status"] == "MATCHED" for row in match_table)
    assert len(match_table) + len(unmatched) + len(ambiguous) == len(all_rows)
    assert all(abs(row["eeg_nearest_sample_error_ms"]) <= 1.000001 for row in match_table)
    for row in match_table:
        eeg = block_lookup[block_key(row)]["eeg"]
        assert row["eeg_sample_nearest_0based"] < eeg["sample_frames"]
    evidence["technical_checks"] = {
        "unique_nemar_keys": True,
        "global_temporal_order": True,
        "status_partition": True,
        "EEG_pointer_within_complete_file": True,
        "maximum_sample_rounding_error_ms": max(
            abs(row["eeg_nearest_sample_error_ms"]) for row in match_table
        ),
        "source_files_unchanged": not changes,
        "EEG_amplitude_values_read": 0,
    }
    save_pilot(evidence, match_table, ambiguous, unmatched, validation)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()
