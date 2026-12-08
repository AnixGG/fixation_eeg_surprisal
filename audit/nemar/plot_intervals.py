"""Within-presentation fixation intervals in the three NR/run-1 recordings."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audit_nemar_nm000279 import DATA, table


def load_events(path):
    out = []
    for i, row in enumerate(table(path)):
        onset = float(row["onset"])
        duration = float(row["duration"])
        amplitude = None
        if row["sacc_amplitude"] != "n/a":
            amplitude = float(row["sacc_amplitude"])
        out.append(
            {
                "row": i + 2,
                "type": row["trial_type"],
                "onset": onset,
                "duration": duration,
                "end": onset + duration,
                "amp": amplitude,
                "has_gaze_xy": row["gaze_x"] != "n/a" and row["gaze_y"] != "n/a",
                "has_saccade_end_xy": row["sacc_endx"] != "n/a" and row["sacc_endy"] != "n/a",
            }
        )
    return out


def intervals(events):
    out = []
    start = None
    stop_triggers = {"trigger_10": "trigger_11", "trigger_12": "trigger_13"}
    for event in events:
        if event["type"] in stop_triggers:
            start = event
        elif start and event["type"] == stop_triggers[start["type"]]:
            out.append([start["onset"], event["onset"]])
            start = None
    return out


def stat(v):
    values = np.asarray(v, dtype=float)
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": int(len(v)),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "p05": float(np.quantile(v, 0.05)),
        "p95": float(np.quantile(v, 0.95)),
        "max": float(v.max()),
        "mean": float(v.mean()),
    }


def save_intervals(out, participant_gaps, summaries):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (participant, gaps_ms) in zip(axes, participant_gaps):
        ax.hist(gaps_ms, bins=np.arange(0, 1201, 20), color="#146b83")
        ax.axvline(450, c="orange")
        ax.axvline(500, c="red", ls="--")
        ax.set(
            title=f"{participant}, pairs={len(gaps_ms)}",
            xlabel="Within-presentation fixation IFI (ms)",
        )
    axes[0].set_ylabel("Count (values >1200 ms omitted in plot only)")
    fig.tight_layout()
    fig.savefig(out / "fixation_intervals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    (out / "fixation_intervals.json").write_text(json.dumps(summaries, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("intervals_generated"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    participant_gaps = []
    summaries = []
    for participant in ("YAG", "YDG", "YIS"):
        events = load_events(
            DATA / f"sub-{participant}/eeg/sub-{participant}_task-nr_run-1_events.tsv"
        )
        fixations = [event for event in events if event["type"] == "fixation"]
        gaps = []
        for start, stop in intervals(events):
            prev_onset = None
            for event in fixations:
                curr_onset = event["onset"]
                if not start <= curr_onset < stop:
                    continue
                if prev_onset is not None:
                    gaps.append(curr_onset - prev_onset)
                prev_onset = curr_onset

        counts = {}
        for limit_ms in [100, 250, 450, 500]:
            limit = limit_ms / 1000 - 1e-9
            counts[str(limit_ms)] = sum(gap < limit for gap in gaps)
        gaps_ms = np.array(gaps) * 1000
        participant_gaps.append((participant, gaps_ms))
        summaries.append(
            {
                "participant": participant,
                "within_presentation_IFI_ms": stat(gaps_ms),
                "within_presentation_IFI_before_ms": counts,
            }
        )
    save_intervals(args.out, participant_gaps, summaries)


if __name__ == "__main__":
    main()
