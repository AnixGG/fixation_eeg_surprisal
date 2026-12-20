"""Replay primary EEG processing from the confirmed NR alignment."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from processing import (
    FS,
    PROTOCOL,
    ROI,
    bounds,
    channel_checks,
    filt,
    mask_roi,
    means,
    signal_for_ref,
)

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "audit/nemar"))
from audit_nemar_nm000279 import DATA, header


def native_decisions(events, signal, valid, blinks):
    rows = []
    roi_mean = signal.mean(axis=1)
    for event in events.itertuples():
        onset = event.fixation_onset
        start_sample_idx, stop_sample_idx = bounds(onset, PROTOCOL["window"])
        epoch_start, epoch_stop = bounds(onset, PROTOCOL["epoch_QC"])
        window_ok = 0 <= start_sample_idx < stop_sample_idx <= len(roi_mean)
        in_presentation = (
            event.presentation_start_s <= onset + 0.25 and onset + 0.45 <= event.presentation_end_s
        )
        native_uv = np.nan
        if window_ok:
            native_uv = np.mean(roi_mean[start_sample_idx:stop_sample_idx])

        epoch_valid = False
        epoch_ptp = np.nan
        if 0 <= epoch_start < epoch_stop <= len(roi_mean):
            epoch_valid = bool(valid[epoch_start:epoch_stop].all())
            epoch = signal[epoch_start:epoch_stop]
            epoch_ptp = np.max(np.ptp(epoch, axis=0))

        starts_before_end = blinks["onset"] < onset + 0.7
        ends_after_start = blinks["end"] > onset - 0.3
        blink_overlap = starts_before_end & ends_after_start
        blink = bool(blink_overlap.any())
        prev_duration = event.previous_fixation_duration
        curr_duration = event.fixation_duration
        amplitude = event.incoming_saccade_amplitude
        all_finite = np.isfinite([prev_duration, amplitude, curr_duration]).all()
        positive_durations = prev_duration > 0 and curr_duration > 0
        ocular_complete = all_finite and positive_durations and amplitude >= 0
        ptp_ok = np.isfinite(epoch_ptp) and epoch_ptp <= 150

        checks = [
            (event.EEG_chain_eligible, "EEG_clock_or_chain_not_verified"),
            (window_ok, "primary_window_outside_EEG"),
            (in_presentation, "primary_window_crosses_presentation"),
            (all_finite, "missing_physical_oculomotor_covariate"),
            (epoch_valid, "masked_interval_or_edge"),
            (ptp_ok, "epoch_ROI_ptp_over150_or_unavailable"),
            (not blink, "blink_guard_overlap"),
        ]
        reasons = ";".join(label for ok, label in checks if not ok)
        rows.append(
            dict(
                observation_id=event.matlab_fixation_id,
                participant_id=event.participant_id,
                run_id=event.run_id,
                sentence_id=event.sentence_id,
                word_id=event.word_id,
                start_sample=start_sample_idx,
                stop_sample_exclusive=stop_sample_idx,
                EEG_chain_eligible=event.EEG_chain_eligible,
                source_window_available=window_ok,
                primary_window_in_presentation=in_presentation,
                oculomotor_complete=ocular_complete,
                eeg_interval_valid=epoch_valid,
                blink_guard_overlap=blink,
                epoch_max_roi_ptp_uv=epoch_ptp,
                native_uv=native_uv,
                eeg_qc_pass=not reasons,
                eeg_exclusion_reasons=reasons,
                native_complete=not reasons and ocular_complete and np.isfinite(native_uv),
            )
        )
    return pd.DataFrame(rows)


def read_blinks(prefix):
    physical = pd.read_csv(
        str(prefix) + "_events.tsv",
        sep="\t",
        usecols=["trial_type", "onset", "duration"],
    )
    is_blink = physical["trial_type"] == "blink"
    blinks = physical.loc[is_blink].copy()
    blinks["end"] = blinks.onset + blinks.duration
    return blinks


def process_run(data, participant, run, events, members, out):
    prefix = data / f"sub-{participant}/eeg/sub-{participant}_task-nr_run-{run}"
    samples, names = read_eeg(prefix)
    checks = channel_checks(samples, participant)
    channels = pd.DataFrame(checks)
    channels["run_id"] = run
    bad = set(channels.loc[channels.technical_bad, "channel"])
    scalp = [name for name in members if name not in bad]
    if len(scalp) != 90 or bad.intersection(ROI):
        raise ValueError(f"{participant} run {run}: frozen reference or ROI unavailable")

    channel_ids = [names.index(name) for name in ROI + ["E8", "E25"]]
    scalp_ids = [names.index(name) for name in scalp]
    ref = signal_for_ref(samples, scalp_ids)
    channels_uv = np.asarray(samples[:, channel_ids], float) * 0.1
    raw = np.c_[channels_uv, ref]
    filtered = filt(raw, 0.1)
    native = filtered[:, : len(ROI)]
    filtered_ref = filtered[:, -1]
    referenced = native - filtered_ref[:, None]

    native_mask, native_bins = mask_roi(native)
    ref_mask, ref_bins = mask_roi(referenced)
    save_masks(out, participant, run, native_mask, ref_mask, native_bins, ref_bins)

    if events.empty:
        return channels, pd.DataFrame()

    blinks = read_blinks(prefix)
    decisions = native_decisions(events, native, native_mask, blinks)
    check_reference(decisions, events, native, filtered_ref, referenced, ref_mask)
    return channels, decisions


def check_reference(decisions, events, native, filtered_ref, referenced, ref_mask):
    native_pass = decisions.native_complete
    all_onsets = events["fixation_onset"].to_numpy()
    onsets = all_onsets[native_pass.to_numpy()]
    roi_mean = native.mean(axis=1) - filtered_ref
    decisions.loc[native_pass, "scalp90_uv"] = means(roi_mean, onsets)[:, 0]

    epoch_ranges = []
    mask_checks = []
    for onset in onsets:
        start, stop = bounds(onset, PROTOCOL["epoch_QC"])
        channel_ranges = np.ptp(referenced[start:stop], axis=0)
        epoch_ranges.append(float(channel_ranges.max()))
        mask_checks.append(ref_mask[start:stop].all())

    decisions.loc[native_pass, "new_epoch_ptp_uv"] = epoch_ranges
    mask_pass = np.asarray(mask_checks, dtype=bool)
    decisions["new_mask_pass"] = pd.Series(pd.NA, index=decisions.index, dtype="boolean")
    decisions.loc[native_pass, "new_mask_pass"] = mask_pass
    updated_ranges = decisions.loc[native_pass, "new_epoch_ptp_uv"]
    ptp_pass = updated_ranges.to_numpy() <= 150
    decisions["retained"] = False
    decisions.loc[native_pass, "retained"] = mask_pass & ptp_pass
    reasons = np.full(len(onsets), "retained_old_and_new_QC", dtype=object)
    reasons[~ptp_pass] = "new_reference_epoch_ptp_gt150"
    reasons[~mask_pass] = "new_reference_mask_or_edge"
    decisions.loc[native_pass, "new_qc_reason"] = reasons


def prepare_output(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "README.md").write_text(
        "# Local EEG replay outputs\n\nEach NPZ contains the native and upper-scalp sample masks and rejected bin starts for one run. channel_checks.csv records per-channel technical checks. qc_decisions.csv records the first-fixation gates. cohort.csv holds the retained observations and primary amplitudes in microvolts.\n"
    )


def save_tables(out, all_channels, all_decisions):
    channels = pd.concat(all_channels)
    channels.to_csv(out / "channel_checks.csv", index=False)

    combined = pd.concat(all_decisions)
    decisions = combined.sort_values("observation_id")
    decisions.to_csv(out / "qc_decisions.csv", index=False)
    cohort = decisions.loc[
        decisions.retained,
        [
            "observation_id",
            "participant_id",
            "run_id",
            "sentence_id",
            "word_id",
            "scalp90_uv",
        ],
    ]
    cohort.to_csv(out / "cohort.csv", index=False)
    return cohort


def save_masks(out, participant, run, native_mask, ref_mask, native_bins, ref_bins):
    np.savez_compressed(
        out / f"{participant}_run{run}.npz",
        old_primary_valid=native_mask,
        new_reference_valid=ref_mask,
        old_bad_bin_starts_s=native_bins,
        new_bad_bin_starts_s=ref_bins,
    )


def read_eeg(prefix):
    vhdr = Path(str(prefix) + "_eeg.vhdr")
    info = header(vhdr)
    names = info["channels"]
    if (
        names != [f"E{i}" for i in range(1, 129)]
        or info["units"] != ["µV"] * 128
        or info["resolution"] != [0.1] * 128
        or info["frequency"] != FS
        or info["binary_format"] != "IEEE_FLOAT_32"
        or info["orientation"] != "MULTIPLEXED"
    ):
        raise ValueError(f"Unexpected BrainVision calibration or format in {vhdr.name}")
    path = vhdr.parent / info["data_file"]
    samples = np.memmap(path, dtype="<f4", mode="r").reshape(-1, 128)
    return samples, names


def load_fixations(alignment):
    path = alignment / "matched_fixations.csv"
    checksums = PUBLIC / "audit/alignment/reference_tables.sha256"
    for line in checksums.read_text().splitlines():
        expected, filename = line.split()
        if filename == "full_generated/matched_fixations.csv":
            break
    else:
        raise ValueError("Missing alignment checksum")

    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("The alignment differs from the audited release")

    cols = [
        "participant_id",
        "condition",
        "run_id",
        "sentence_id",
        "word_id",
        "within_word_fixation",
        "matlab_fixation_id",
        "fixation_onset",
        "presentation_start_s",
        "presentation_end_s",
        "previous_fixation_duration",
        "incoming_saccade_amplitude",
        "fixation_duration",
        "EEG_chain_eligible",
    ]
    matches = pd.read_csv(path, usecols=cols)
    is_nr = matches["condition"] == "NR"
    first_visit = matches["within_word_fixation"] == 1
    first = matches.loc[is_nr & first_visit]
    if first.matlab_fixation_id.duplicated().any() or first.EEG_chain_eligible.dtype != bool:
        raise ValueError("Invalid observation IDs or chain flags")
    return first


def check_coordinates(nemar, participant, membership, members):
    coordinates = pd.read_csv(
        nemar / f"sub-{participant}/eeg/sub-{participant}_space-CapTrak_electrodes.tsv",
        sep="\t",
    )
    scalp = coordinates.loc[coordinates.z >= 0.02, "name"].tolist()
    axes = ["x", "y", "z"]
    same_positions = np.array_equal(coordinates[axes], membership[axes])
    if scalp != members or not same_positions:
        raise ValueError(f"Head coordinates differ from the frozen template: {participant}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, default=PUBLIC / "audit/alignment/full_generated")
    parser.add_argument("--nemar", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    first_fixations = load_fixations(args.alignment)
    membership = pd.read_csv(HERE / "channel_membership.csv")
    members = membership.loc[membership.reference_member, "name"].tolist()
    out = args.out.resolve()
    if out.is_relative_to(args.nemar.resolve()) or out.is_relative_to(args.alignment.resolve()):
        raise ValueError("Choose a new output outside the inputs")
    prepare_output(out)
    all_channels = []
    all_decisions = []
    for participant in sorted(first_fixations.participant_id.unique()):
        check_coordinates(args.nemar, participant, membership, members)
        is_participant = first_fixations["participant_id"] == participant
        for run in range(1, 8):
            print(f"{participant} NR run {run}", flush=True)
            is_run = first_fixations["run_id"] == run
            subset = first_fixations.loc[is_participant & is_run]
            channels, decisions = process_run(args.nemar, participant, run, subset, members, out)
            all_channels.append(channels)
            if not decisions.empty:
                all_decisions.append(decisions)
    cohort = save_tables(out, all_channels, all_decisions)
    print(
        f"{len(cohort)} retained observations from {cohort.participant_id.nunique()} participants"
    )


if __name__ == "__main__":
    main()
