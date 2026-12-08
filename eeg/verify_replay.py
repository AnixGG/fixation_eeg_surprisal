"""Compare a fresh public run with the archived release fingerprints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def mask_hash(folder):
    masks = hashlib.sha256()
    for path in sorted(folder.glob("*_run*.npz")):
        masks.update(path.name.encode() + b"\0")
        with np.load(path, allow_pickle=False) as arrays:
            for key in sorted(arrays.files):
                dtype = "u1" if key.endswith("_valid") else "<f8"
                values = arrays[key].astype(dtype)
                masks.update(key.encode() + b"\0")
                masks.update(len(values).to_bytes(8, "little"))
                masks.update(values.tobytes())
    return masks.hexdigest()


def signature(folder):
    qc = pd.read_csv(folder / "qc_decisions.csv").sort_values("observation_id")
    cols = [
        "observation_id",
        "start_sample",
        "stop_sample_exclusive",
        "EEG_chain_eligible",
        "source_window_available",
        "primary_window_in_presentation",
        "oculomotor_complete",
        "eeg_interval_valid",
        "blink_guard_overlap",
        "eeg_qc_pass",
        "eeg_exclusion_reasons",
        "native_complete",
        "new_mask_pass",
        "new_qc_reason",
        "retained",
    ]
    rows = qc[cols].to_csv(index=False, lineterminator="\n")
    channels = pd.read_csv(folder / "channel_checks.csv")
    channels = channels.sort_values(["participant", "run_id", "channel"])
    flag_cols = ["participant", "run_id", "channel", "ROI", "technical_bad"]
    channel_flags = channels[flag_cols].to_csv(index=False, lineterminator="\n")

    cohort = pd.read_csv(folder / "cohort.csv").sort_values("observation_id")
    ids = "\n".join(cohort.observation_id)
    amplitudes = cohort.scalp90_uv.to_numpy("<f8")
    return {
        "cohort_ids": hashlib.sha256(ids.encode()).hexdigest(),
        "primary_amplitudes_float64_le": hashlib.sha256(amplitudes.tobytes()).hexdigest(),
        "channel_flags": hashlib.sha256(channel_flags.encode()).hexdigest(),
        "window_indices_and_QC_decisions": hashlib.sha256(rows.encode()).hexdigest(),
        "continuous_masks_and_bad_bins": mask_hash(folder),
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=here / "generated",
        help="Completed preprocessing directory",
    )
    args = parser.parse_args()
    reference = json.loads((here / "reproduction.json").read_text())
    expected = reference["exact_replay_sha256"]
    actual = signature(args.out)
    differences = []
    for name in expected:
        if actual[name] != expected[name]:
            differences.append(name)
    if differences:
        raise SystemExit("Exact replay differs for " + ", ".join(differences))
    print(
        "Exact replay matches for observation IDs, EEG values, channels, window indices and masks."
    )


if __name__ == "__main__":
    main()
