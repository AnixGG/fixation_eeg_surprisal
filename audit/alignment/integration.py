"""Extend the existing audited clock/duration/gaze matching, without EEG fits."""

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import audit_zuco2_alignment as alignment
import h5py
import numpy as np
import pandas as pd

ROOT, DATA, PUBLIC = alignment.ROOT, alignment.DATA, alignment.PUBLIC
CONFIG = {"matching": json.loads(Path(__file__).with_name("matching.json").read_text())}


def clean(x):
    if isinstance(x, dict):
        return {str(key): clean(value) for key, value in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(value) for value in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def jwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".writing",
        delete=False,
    ) as f:
        f.write(json.dumps(clean(value), ensure_ascii=False, indent=2) + "\n")
        tmp = Path(f.name)
    tmp.replace(path)


def jread(p):
    return json.loads(Path(p).read_text())


def sha(p):
    digest = hashlib.sha256()
    with Path(p).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csvwrite(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    alignment.write_csv(path, rows, mode="w")


def log(msg):
    print(time.strftime("%H:%M:%S") + " " + str(msg), flush=True)


def mat_sent(f, p, sid):
    sentences = f["sentenceData"]
    words = alignment.ref(f, sentences, "word", sid - 1)
    if not isinstance(words, h5py.Group):
        return alignment.mat_sent(f, p, "NR", sid)
    needed = {"inSacc_amp", "inSacc_duration", "rawET", "fixPositions"}
    if needed.issubset(words.keys()):
        return alignment.mat_sent(f, p, "NR", sid)
    content = alignment.ref(f, sentences, "content", sid - 1)
    text = alignment.txt(content)
    sentence = {
        "participant": p,
        "condition": "NR",
        "sentence_id": sid,
        "text": text,
        "events": [],
        "words": [],
        "missing_optional_word_fields": sorted(needed - set(words.keys())),
        "word_fields_checked": list(words.keys()),
    }

    def value(field, word_idx):
        return alignment.ref(f, words, field, word_idx) if field in words else None

    def nums(field, word_idx):
        x = value(field, word_idx)
        return alignment.nums(x) if x is not None else np.array([])

    for word_idx in range(words["content"].shape[0]):
        word = alignment.txt(value("content", word_idx))
        nfix = alignment.scalar(value("nFixations", word_idx))
        positions = nums("fixPositions", word_idx)
        amplitudes = nums("inSacc_amp", word_idx).tolist()
        durations = nums("inSacc_duration", word_idx).tolist()
        cells = value("rawET", word_idx)
        refs = []
        if cells is not None and h5py.check_dtype(ref=cells.dtype) and not alignment.empty(cells):
            refs = cells[()].ravel()
        sentence["words"].append(
            {"word_id": word_idx + 1, "word": word, "nfix": nfix, "incoming_amplitudes": amplitudes}
        )
        count = max(len(refs), int(nfix or 0))
        single_amp = amplitudes[0] if nfix == 1 and len(amplitudes) == 1 else None
        single_duration = durations[0] if nfix == 1 and len(durations) == 1 else None
        reason = "missing_or_invalid_rawET"
        if cells is None:
            reason = "rawET_field_absent_in_checked_word_struct"
        for fix_idx in range(count):
            fix_position = None
            if fix_idx < len(positions):
                fix_position = alignment.finite(positions[fix_idx])
            event = {
                "participant_id": p,
                "condition": "NR",
                "sentence_id": sid,
                "word_id": word_idx + 1,
                "word": word,
                "word_length": len(word) if word else None,
                "word_count": words["content"].shape[0],
                "within_word_fixation": fix_idx + 1,
                "matlab_fixation_id": f"{p}/NR/s{sid}/w{word_idx + 1}/f{fix_idx + 1}",
                "source_file_matlab": alignment.rel(Path(f.filename)),
                "matlab_fixPosition": fix_position,
                "matlab_word_nfix": nfix,
                "matlab_incoming_amplitudes": amplitudes,
                "matlab_single_fix_incoming_amp": single_amp,
                "matlab_single_fix_incoming_duration_samples": single_duration,
                "wordbounds": None,
                "status": "INVALID",
                "reason": reason,
            }
            if fix_idx < len(refs) and refs[fix_idx]:
                alignment.read_raw_et(event, f[refs[fix_idx]], sid, word_idx, fix_idx)
            sentence["events"].append(event)
    return sentence


def anchor_clock(sentences, runs, run_id):
    diagnostics = []
    chosen = []
    first, last = CONFIG["matching"]["canonical_sentence_ranges"][run_id - 1]
    middle = (first + last) // 2
    zones = [
        [first + i for i in range(5)],
        [middle + i for i in [0, -1, 1, -2, 2]],
        [last - i for i in range(5)],
    ]
    for zone in zones:
        selected = None
        for sentence_id in zone:
            sentence = sentences[sentence_id]
            groups = alignment.offset_clusters(sentence, runs)
            best = groups[0] if groups else None
            rivals = alignment.competing_groups(groups) if groups else []
            rival = rivals[0]["count"] if rivals else 0
            accepted = alignment.supports_clock(best, run_id, rival)
            diagnostics.append(
                {
                    "sentence_id": sentence_id,
                    "accepted": accepted,
                    "best": alignment.cluster_summary(best) if best else None,
                    "rival_count": rival,
                }
            )
            if accepted:
                selected = sentence
                break
        if selected:
            chosen.append(selected)
    if len(chosen) == 3:
        clock = alignment.calibrate(chosen, runs, run_id)
    else:
        clock = {
            "accepted": False,
            "constant_offset_ms": None,
            "reason": "fewer_than3_supported_anchor_zones",
        }
    clock["search_diagnostics"] = diagnostics
    clock["selected_sentence_ids"] = [sentence["sentence_id"] for sentence in chosen]
    return clock


def containing_interval(sentence, run, clock):
    valid = [e for e in sentence["events"] if e["status"] != "INVALID"]
    if not clock["accepted"] or not valid:
        return None
    offset = clock["constant_offset_ms"]
    times_ms = [event["start_ms"] - offset for event in valid]
    predicted = np.array(times_ms) / 1000
    hits = []
    for interval in run["intervals"]:
        after_start = predicted >= interval["start"] - 0.004
        before_end = predicted < interval["end"] + 0.004
        if np.all(after_start & before_end):
            hits.append(interval)
    if len(hits) == 1:
        return hits[0]
    return None


def negative_control(sentence, run, test, rival, participant, run_id):
    groups = alignment.offset_clusters(sentence, [run])
    best = groups[0] if groups else None
    return {
        "participant_id": participant,
        "run_id": run_id,
        "sentence_id": sentence["sentence_id"],
        "test": test,
        **rival,
        "strongest_island_count": best["count"] if best else 0,
        "false_sequence_accepted": alignment.has_sequence(best),
    }


def reuse_match(original, run, pilot_matches, fixation_id):
    known = pilot_matches[fixation_id]
    event_idx = int(known["nemar_event_row_including_header"]) - 2
    fixation = run["events"][event_idx]
    assert (
        fixation["type"] == "fixation"
        and abs(fixation["onset"] - float(known["fixation_onset"])) < 1e-10
    )
    assert (
        original.get("rawET_values_sha256_float64_le")
        == known["matlab_rawET_values_sha256_float64_le"]
    ), fixation_id
    row = dict(known)
    row["prior_match_reused"] = True
    return row


def match_sentence(sentence, block, run, pilot_matches, word_lookup, matches, decisions):
    participant = block["participant"]
    run_id = block["run"]
    sentence_id = sentence["sentence_id"]
    clock = block["clock"]
    eeg = block["eeg"]
    calibration_ids = clock.get("selected_sentence_ids", [])
    sentence["split"] = "calibration" if sentence_id in calibration_ids else "extension_holdout"
    interval = containing_interval(sentence, run, clock)
    new_events = []
    for event in sentence["events"]:
        if event["matlab_fixation_id"] not in pilot_matches:
            new_events.append(event)
    new_sentence = {**sentence, "events": new_events}
    rows = alignment.align(new_sentence, run, clock, word_lookup=word_lookup, interval=interval)
    by_id = {event["matlab_fixation_id"]: event for event in rows}
    for original in sentence["events"]:
        fixation_id = original["matlab_fixation_id"]
        aligned = by_id.get(fixation_id)
        reused = fixation_id in pilot_matches
        row = None
        if reused:
            row = reuse_match(original, run, pilot_matches, fixation_id)
            state = "MATCHED"
            reason = "existing_validated_pair_source_hash_and_event_identity_checked"
        else:
            state = aligned["status"]
            reason = aligned["reason"]
            if state == "MATCHED":
                row = alignment.confirmed_csv(aligned, block)
                row["prior_match_reused"] = False
        if state == "MATCHED":
            matches.append(row)
            row.update(
                sentence_text=sentence["text"],
                presentation_start_s=interval["start"] if interval else None,
                presentation_end_s=interval["end"] if interval else None,
                previous_fixation_source="NEMAR full physical fixation stream, previous by onset",
                incoming_saccade_source="NEMAR nearest preceding saccade end within4ms",
                previous_is_physical_stream_event=True,
                first_saved_fixation=int(original["within_word_fixation"]) == 1,
                EEG_chain_eligible=bool(
                    eeg["complete"]
                    and eeg["EEG_clock_verified"]
                    and float(row["fixation_onset"]) <= eeg["last_sample_s"]
                ),
            )
        decisions.append(
            {
                "participant_id": participant,
                "condition": "NR",
                "run_id": run_id,
                "sentence_id": sentence_id,
                "word_id": original["word_id"],
                "word": original["word"],
                "matlab_fixation_id": fixation_id,
                "within_word_fixation": original["within_word_fixation"],
                "status": state,
                "reason": reason,
                "prior_pair_reused": reused,
                "matlab_single_fix_incoming_amp": original.get("matlab_single_fix_incoming_amp"),
                "matlab_amp_error_deg": row.get("incoming_amp_error_deg_single_fix_words")
                if state == "MATCHED"
                else None,
            }
        )


def remove_collisions(matches, decisions):
    counts = Counter(match["nemar_fixation_id"] for match in matches)
    duplicates = {k for k, v in counts.items() if v > 1}
    conflicts = set()
    for match in matches:
        if match["nemar_fixation_id"] in duplicates:
            conflicts.add(match["matlab_fixation_id"])
    for decision in decisions:
        if decision["matlab_fixation_id"] in conflicts:
            decision.update(status="AMBIGUOUS", reason="cross_sentence_duplicate_NEMAR_event")
    matches = [match for match in matches if match["matlab_fixation_id"] not in conflicts]
    assert len(set(match["matlab_fixation_id"] for match in matches)) == len(matches)
    assert len(set(match["nemar_fixation_id"] for match in matches)) == len(matches)
    return matches, duplicates


def save_tables(OUT, matches, decisions, words_out, sent_out, negatives, blocks, source_meta):
    csvwrite(OUT / "matched_fixations.csv", matches)
    csvwrite(OUT / "matching_decisions.csv", decisions)
    csvwrite(OUT / "words_catalog.csv", words_out)
    csvwrite(OUT / "sentences_catalog.csv", sent_out)
    csvwrite(OUT / "matching_negative_controls.csv", negatives)
    jwrite(OUT / "alignment_blocks.json", blocks)
    jwrite(OUT / "matlab_input_integrity.json", source_meta)
    jwrite(OUT / "matching_input_integrity.json", alignment.SOURCES)


def add_catalog_rows(sentences, participant, sent_out, words_out):
    for sentence_id, sentence in sentences.items():
        sent_out.append(
            {
                "participant_id": participant,
                "sentence_id": sentence_id,
                "text": sentence["text"],
                "word_count": len(sentence["words"]),
                "matlab_fixation_slots": len(sentence["events"]),
                "missing_checked_word_fields": sentence.get("missing_optional_word_fields", []),
            }
        )
        for word in sentence["words"]:
            words_out.append(
                {
                    "participant_id": participant,
                    "sentence_id": sentence_id,
                    "word_id": word["word_id"],
                    "word": word["word"],
                    "sentence_text": sentence["text"],
                    "nfix_saved": word["nfix"],
                    "matlab_incoming_amplitudes": word["incoming_amplitudes"],
                }
            )


def load_pilot(pilot):
    matches = pd.read_csv(pilot / "matches.csv", keep_default_na=False)
    nr_matches = matches[matches["condition"] == "NR"]
    pilot_matches = {}
    for row in nr_matches.to_dict("records"):
        pilot_matches[row["matlab_fixation_id"]] = row

    evidence = jread(pilot / "evidence.json")
    pilot_blocks = {}
    for block in evidence["blocks"]:
        if block["condition"] == "NR":
            key = block["participant"], block["run"]
            pilot_blocks[key] = block
    return pilot_matches, pilot_blocks


def add_controls(sentences, runs, block, negatives):
    first_id, last_id = block["canonical_sentence_range"]
    clock = block["clock"]
    participant = block["participant"]
    run_id = block["run"]
    controls = []
    for sentence_id in range(first_id, last_id + 1):
        if sentence_id in clock.get("selected_sentence_ids", []):
            continue
        if len(sentences[sentence_id]["events"]) >= 8:
            controls.append(sentences[sentence_id])
    if not controls or not clock["accepted"]:
        return
    sentence = controls[len(controls) // 2]
    wrong_run = runs[run_id % 7]
    negatives.append(
        negative_control(
            sentence,
            wrong_run,
            "wrong_run_free_clock",
            {"rival_run": wrong_run["run"]},
            participant,
            run_id,
        )
    )
    other = "YDG" if participant != "YDG" else "YAG"
    other_run = alignment.load_run(other, "NR", run_id)
    negatives.append(
        negative_control(
            sentence,
            other_run,
            "wrong_participant_free_clock",
            {"rival_participant": other},
            participant,
            run_id,
        )
    )


def read_sentences(path, participant):
    with h5py.File(path, "r") as mat_file:
        sentence_count = mat_file["sentenceData"]["word"].shape[0]
        assert sentence_count == 349, (participant, sentence_count)
        sentences = {}
        for sentence_id in range(1, sentence_count + 1):
            sentences[sentence_id] = mat_sent(mat_file, participant, sentence_id)
    return sentences


def prepare_block(participant, run_id, run_data, runs, sentences, pilot_blocks, manifest_size):
    first_id, last_id = CONFIG["matching"]["canonical_sentence_ranges"][run_id - 1]
    if (participant, run_id) in pilot_blocks:
        clock = deepcopy(pilot_blocks[participant, run_id]["clock"])
    else:
        clock = anchor_clock(sentences, runs, run_id)
    eeg = alignment.header_info(run_data, manifest_size)
    block = {
        "participant": participant,
        "condition": "NR",
        "run": run_id,
        "clock": clock,
        "eeg": eeg,
        "canonical_sentence_range": [first_id, last_id],
        "presentation_count": len(run_data["intervals"]),
        "expected_count": last_id - first_id + 1,
        "reused_prior_clock": (participant, run_id) in pilot_blocks,
    }
    return block


def run(OUT, pilot):
    start = time.monotonic()
    paths = sorted((ROOT / "data/train").glob("*_NR.mat"))
    participants = [path.stem[7:-3] for path in paths]
    assert len(participants) == 16, participants
    manifest = jread(PUBLIC / "data/nemar_manifest.json")
    manifest_size = {r["path"]: r["size"] for r in manifest}
    pilot_matches, pilot_blocks = load_pilot(pilot)
    decisions = []
    matches = []
    word_rows = []
    sentence_rows = []
    blocks = []
    negatives = []
    source_meta = []
    for path, participant in zip(paths, participants):
        log(f"{participant}: read MATLAB ET and all NR events")
        source_meta.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "sha256": sha(path),
            }
        )
        runs = [alignment.load_run(participant, "NR", r) for r in range(1, 8)]
        lookup_path = (
            DATA
            / f"derivatives/reading_measures/sub-{participant}/sub-{participant}_task-nr_desc-wordmeasures_beh.tsv"
        )
        alignment.track(lookup_path)
        word_lookup = alignment.read_words(lookup_path)
        sentences = read_sentences(path, participant)
        add_catalog_rows(sentences, participant, sentence_rows, word_rows)
        for run_id, run_data in enumerate(runs, 1):
            block = prepare_block(
                participant, run_id, run_data, runs, sentences, pilot_blocks, manifest_size
            )
            first_id, last_id = block["canonical_sentence_range"]
            clock = block["clock"]
            blocks.append(block)
            log(
                f"{participant}/run{run_id}: clock={clock['accepted']}, presentations={len(run_data['intervals'])}"
            )
            for sentence_id in range(first_id, last_id + 1):
                match_sentence(
                    sentences[sentence_id],
                    block,
                    run_data,
                    pilot_matches,
                    word_lookup,
                    matches,
                    decisions,
                )
            add_controls(sentences, runs, block, negatives)
    matches, duplicates = remove_collisions(matches, decisions)
    counts = Counter(d["status"] for d in decisions)
    save_tables(OUT, matches, decisions, word_rows, sentence_rows, negatives, blocks, source_meta)
    prior_ids = set(pilot_matches)
    reused_now = {m["matlab_fixation_id"] for m in matches if m["prior_match_reused"]}
    result = {
        "participants": participants,
        "source_participants": len(participants),
        "source_sentences_participant": len(sentence_rows),
        "source_words_participant": len(word_rows),
        "MAT_fixation_slots": len(decisions),
        "status_counts": counts,
        "matched_fixations": len(matches),
        "participants_matched": len(set(m["participant_id"] for m in matches)),
        "clock_accepted_runs": sum(b["clock"]["accepted"] for b in blocks),
        "total_runs": len(blocks),
        "reused_prior_matches": len(reused_now),
        "prior_pairs_not_reused": sorted(prior_ids - reused_now),
        "cross_sentence_collisions": len(duplicates),
        "negative_control_false_accepts": sum(n["false_sequence_accepted"] for n in negatives),
        "elapsed_seconds": time.monotonic() - start,
    }
    jwrite(OUT / "integration_summary.json", result)
    return result


def fixation_neighbors(events):
    fixations = events[events["trial_type"] == "fixation"]
    fixes = fixations.sort_values("onset", kind="stable")
    rows = fixes.index.to_series()
    fixes["prev_row"] = rows.shift()
    fixes["prev_duration"] = fixes.duration.shift()
    fixes["next_row"] = rows.shift(-1)
    fixes["next_onset"] = fixes.onset.shift(-1)

    return fixes


def saccade_errors(events, incoming):
    rows = incoming["incoming_saccade_row"].astype(int)
    saccades = events.loc[rows].copy()
    saccades.index = incoming.index
    gap = incoming.fixation_onset - saccades.onset - saccades.duration
    amp_error = (incoming.incoming_saccade_amplitude - saccades.sacc_amplitude).abs()
    wrong_type = saccades["trial_type"] != "saccade"
    wrong_gap = ~gap.between(-1e-9, 0.0040001)
    return wrong_type | wrong_gap | (amp_error > 1e-10)


def check_physical_events(OUT):
    matches = pd.read_csv(OUT / "matched_fixations.csv")
    summary = []
    errors = []
    for (participant, run), group in matches.groupby(["participant_id", "run_id"]):
        path = ROOT / group.iloc[0].source_file_nemar
        events = pd.read_csv(path, sep="\t", na_values=["n/a"])
        events.index += 2
        fixes = fixation_neighbors(events)
        group = group.set_index("nemar_event_row_including_header")
        current = fixes.loc[group.index]
        prev = current.prev_row.notna()
        following = current.next_row.notna()
        failed = pd.DataFrame(index=group.index)
        failed["current_duration"] = (current.duration - group.fixation_duration).abs() > 1e-10
        prev_error = (current.prev_duration - group.previous_fixation_duration).abs()
        failed["previous_physical_fixation"] = prev & (
            (current.prev_row != group.previous_fixation_row) | (prev_error > 1e-10)
        )
        next_error = (current.next_onset - group.next_fixation_onset).abs()
        failed["next_physical_fixation"] = following & (
            (current.next_row != group.next_fixation_row) | (next_error > 1e-10)
        )

        incoming = group[np.isfinite(group.incoming_saccade_row)]
        failed["incoming_saccade"] = False
        failed.loc[incoming.index, "incoming_saccade"] = saccade_errors(events, incoming)
        invalid = failed[failed.any(axis=1)]
        for row, checks in invalid.iterrows():
            for reason in checks.index[checks]:
                errors.append([group.at[row, "matlab_fixation_id"], reason])
        summary.append(
            {
                "participant_id": participant,
                "run": run,
                "matched_events_checked": len(group),
                "previous_physical_checked": int(prev.sum()),
                "next_physical_checked": int(following.sum()),
                "incoming_saccade_checked": len(incoming),
            }
        )
    csvwrite(OUT / "physical_event_covariate_checks.csv", summary)
    jwrite(OUT / "physical_event_check_errors.json", errors)
    assert not errors, errors[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot", type=Path, default=alignment.OUT, help="Output of the bounded alignment"
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("full_generated"))
    args = parser.parse_args()
    out = args.out.resolve()
    if (
        out == ROOT
        or out.is_relative_to(ROOT / "data")
        or out.is_relative_to(DATA)
        or out == args.pilot.resolve()
    ):
        raise ValueError("Choose an output outside the input datasets and pilot")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {out}")
    print(json.dumps(run(out, args.pilot), indent=2))
    check_physical_events(out)


if __name__ == "__main__":
    main()
