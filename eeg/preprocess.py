"""Replay primary EEG processing from the confirmed NR alignment."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from processing import (
    FS,
    ROI,
    PROTOCOL,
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
    y = signal.mean(axis=1)
    for event in events.itertuples():
        onset = event.fixation_onset
        a, b = bounds(onset, PROTOCOL["window"])
        epoch_start, epoch_stop = bounds(onset, PROTOCOL["epoch_QC"])
        window = 0 <= a < b <= len(y)
        presentation = (
            event.presentation_start_s <= onset + 0.25
            and onset + 0.45 <= event.presentation_end_s
        )
        epoch = 0 <= epoch_start < epoch_stop <= len(y)
        clean = bool(epoch and valid[epoch_start:epoch_stop].all())
        ptp = (
            np.max(np.ptp(signal[epoch_start:epoch_stop], axis=0)) if epoch else np.nan
        )
        blink = bool(((blinks.onset < onset + 0.7) & (blinks.end > onset - 0.3)).any())
        physical = np.isfinite(
            [
                event.previous_fixation_duration,
                event.incoming_saccade_amplitude,
                event.fixation_duration,
            ]
        ).all()
        ocular = (
            physical
            and event.previous_fixation_duration > 0
            and event.fixation_duration > 0
            and event.incoming_saccade_amplitude >= 0
        )
        checks = [
            (event.EEG_chain_eligible, "EEG_clock_or_chain_not_verified"),
            (window, "primary_window_outside_EEG"),
            (presentation, "primary_window_crosses_presentation"),
            (physical, "missing_physical_oculomotor_covariate"),
            (clean, "masked_interval_or_edge"),
            (np.isfinite(ptp) and ptp <= 150, "epoch_ROI_ptp_over150_or_unavailable"),
            (not blink, "blink_guard_overlap"),
        ]
        reasons = ";".join(label for ok, label in checks if not ok)
        native_uv = np.mean(y[a:b]) if window else np.nan
        rows.append(
            dict(
                observation_id=event.matlab_fixation_id,
                participant_id=event.participant_id,
                run_id=event.run_id,
                sentence_id=event.sentence_id,
                word_id=event.word_id,
                start_sample=a,
                stop_sample_exclusive=b,
                EEG_chain_eligible=event.EEG_chain_eligible,
                source_window_available=window,
                primary_window_in_presentation=presentation,
                oculomotor_complete=ocular,
                eeg_interval_valid=clean,
                blink_guard_overlap=blink,
                epoch_max_roi_ptp_uv=ptp,
                native_uv=native_uv,
                eeg_qc_pass=not reasons,
                eeg_exclusion_reasons=reasons,
                native_complete=not reasons and ocular and np.isfinite(native_uv),
            )
        )
    return pd.DataFrame(rows)


def process_run(data, participant, run, events, members, out):
    prefix = data / f"sub-{participant}/eeg/sub-{participant}_task-nr_run-{run}"
    samples, names = read_eeg(prefix)
    channels = pd.DataFrame(channel_checks(samples, participant)).assign(run_id=run)
    bad = set(channels.loc[channels.technical_bad, "channel"])
    scalp = [name for name in members if name not in bad]
    if len(scalp) != 90 or bad.intersection(ROI):
        raise ValueError(
            f"{participant} run {run}: frozen reference or ROI unavailable"
        )
    ids = [names.index(v) for v in ROI + ["E8", "E25"]]
    ref = signal_for_ref(samples, [names.index(v) for v in scalp])
    raw = np.c_[np.asarray(samples[:, ids], float) * 0.1, ref]
    filtered = filt(raw, 0.1)
    native = filtered[:, :8]
    referenced = native - filtered[:, 10, None]
    native_mask, native_bins = mask_roi(native)
    ref_mask, ref_bins = mask_roi(referenced)
    save_masks(out, participant, run, native_mask, ref_mask, native_bins, ref_bins)
    if events.empty:
        return channels, pd.DataFrame()
    physical = pd.read_csv(
        str(prefix) + "_events.tsv",
        sep="\t",
        usecols=["trial_type", "onset", "duration"],
    )
    blinks = physical.loc[physical.trial_type.eq("blink")].copy()
    blinks["end"] = blinks.onset + blinks.duration
    decisions = native_decisions(events, native, native_mask, blinks)
    retained = decisions.native_complete
    onsets = events.fixation_onset.to_numpy()[retained.to_numpy()]
    y = native.mean(axis=1) - filtered[:, 10]
    windows = [bounds(onset, PROTOCOL["epoch_QC"]) for onset in onsets]
    decisions.loc[retained, "scalp90_uv"] = means(y, onsets)[:, 0]
    ranges = []
    passed = []
    for start, stop in windows:
        channel_ranges = np.ptp(referenced[start:stop], axis=0)
        ranges.append(float(channel_ranges.max()))
        passed.append(ref_mask[start:stop].all())
    decisions.loc[retained, "new_epoch_ptp_uv"] = ranges
    mask_pass = np.asarray(passed, dtype=bool)
    decisions["new_mask_pass"] = pd.Series(
        pd.NA, index=decisions.index, dtype="boolean"
    )
    decisions.loc[retained, "new_mask_pass"] = mask_pass
    ptp_pass = decisions.loc[retained, "new_epoch_ptp_uv"].to_numpy() <= 150
    decisions["retained"] = False
    decisions.loc[retained, "retained"] = mask_pass & ptp_pass
    reasons = np.full(len(onsets), "retained_old_and_new_QC", dtype=object)
    reasons[~ptp_pass] = "new_reference_epoch_ptp_gt150"
    reasons[~mask_pass] = "new_reference_mask_or_edge"
    decisions.loc[retained, "new_qc_reason"] = reasons
    return channels, decisions


def prepare_output(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "README.md").write_text(
        "# Local EEG replay outputs\n\nEach NPZ contains the native and upper-scalp sample masks and rejected bin starts for one run. channel_checks.csv records per-channel technical checks. qc_decisions.csv records the first-fixation gates. cohort.csv holds the retained observations and primary amplitudes in microvolts.\n"
    )


def save_tables(out, all_channels, all_decisions):
    pd.concat(all_channels).to_csv(out / "channel_checks.csv", index=False)
    decisions = pd.concat(all_decisions).sort_values("observation_id")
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
    h = header(vhdr)
    names = h["channels"]
    if (
        names != [f"E{i}" for i in range(1, 129)]
        or h["units"] != ["µV"] * 128
        or h["resolution"] != [0.1] * 128
        or h["frequency"] != FS
        or h["binary_format"] != "IEEE_FLOAT_32"
        or h["orientation"] != "MULTIPLEXED"
    ):
        raise ValueError(f"Unexpected BrainVision calibration or format in {vhdr.name}")
    samples = np.memmap(vhdr.parent / h["data_file"], dtype="<f4", mode="r").reshape(
        -1, 128
    )
    return samples, names


def load_fixations(alignment):
    path = alignment / "matched_fixations.csv"
    hashes = (
        (PUBLIC / "audit/alignment/reference_tables.sha256").read_text().splitlines()
    )
    expected = next(
        line.split()[0]
        for line in hashes
        if line.split()[1] == "full_generated/matched_fixations.csv"
    )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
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
    first = matches.loc[matches.condition.eq("NR") & matches.within_word_fixation.eq(1)]
    if (
        first.matlab_fixation_id.duplicated().any()
        or first.EEG_chain_eligible.dtype != bool
    ):
        raise ValueError("Invalid observation IDs or chain flags")
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alignment", type=Path, default=PUBLIC / "audit/alignment/full_generated"
    )
    parser.add_argument("--nemar", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    first = load_fixations(args.alignment)
    membership = pd.read_csv(HERE / "channel_membership.csv")
    members = membership.loc[membership.reference_member, "name"].tolist()
    out = args.out.resolve()
    if out.is_relative_to(args.nemar.resolve()) or out.is_relative_to(
        args.alignment.resolve()
    ):
        raise ValueError("Choose a new output outside the inputs")
    prepare_output(out)
    all_channels, all_decisions = [], []
    for p in sorted(first.participant_id.unique()):
        coords = pd.read_csv(
            args.nemar / f"sub-{p}/eeg/sub-{p}_space-CapTrak_electrodes.tsv", sep="\t"
        )
        scalp = coords.loc[coords.z >= 0.02, "name"].tolist()
        axes = ["x", "y", "z"]
        same_positions = np.array_equal(coords[axes], membership[axes])
        if scalp != members or not same_positions:
            raise ValueError(f"Head coordinates differ from the frozen template: {p}")
        for run in range(1, 8):
            print(f"{p} NR run {run}", flush=True)
            subset = first.loc[first.participant_id.eq(p) & first.run_id.eq(run)]
            channels, decisions = process_run(args.nemar, p, run, subset, members, out)
            all_channels.append(channels)
            if not decisions.empty:
                all_decisions.append(decisions)
    cohort = save_tables(out, all_channels, all_decisions)
    print(
        f"{len(cohort)} retained observations from {cohort.participant_id.nunique()} participants"
    )


if __name__ == "__main__":
    main()
