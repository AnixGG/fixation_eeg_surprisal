"""Continuous filtering, channel checks and window rules from the ZuCo audits."""

import json
from pathlib import Path

import numpy as np
from scipy import signal

PROTOCOL = json.loads(Path(__file__).with_name("processing.json").read_text())
FS = PROTOCOL["fs_hz"]
ROI = PROTOCOL["ROI"]
RI = [int(channel[1:]) - 1 for channel in ROI]


def longest_same(values):
    changes = np.flatnonzero(np.diff(values) != 0) + 1
    edges = np.r_[0, changes, len(values)]
    lengths = np.diff(edges)
    longest = np.argmax(lengths)
    return int(lengths[longest]), int(edges[longest])


def channel_checks(samples, participant):
    sd = np.std(np.asarray(samples[::25], float) * 0.1, axis=0)
    log_sd = np.log10(np.maximum(sd, 1e-12))
    median = np.median(log_sd)
    mad = 1.4826 * np.median(abs(log_sd - median))
    rows = []
    for index in range(128):
        values = np.asarray(samples[:, index], float) * 0.1
        length, start = longest_same(values)
        end = len(values) // 2500 * 2500
        chunks = values[:end].reshape(-1, 2500)
        flat = int(np.sum(np.ptp(chunks, axis=1) < 0.5))
        missing = int(np.sum(~np.isfinite(values)))
        bad = missing > 0 or length / FS >= 5 or flat > 0
        rows.append(
            {
                "participant": participant,
                "channel": f"E{index + 1}",
                "nonfinite_count": missing,
                "longest_exact_plateau_s": length / FS,
                "plateau_start_s": start / FS,
                "plateau_value_uv": values[start],
                "flat_5s_windows": flat,
                "sd_20hz_decimated_uv": sd[index],
                "log_sd_robust_z": (log_sd[index] - median) / mad,
                "technical_bad": bad,
                "ROI": index in RI,
                "action": "excluded, no interpolation"
                if bad
                else "retained; variance flags require review",
            }
        )
    return rows


def sos(hp, lp=30):
    b, a = signal.iirnotch(50, 30, fs=FS)
    notch = signal.tf2sos(b, a)
    high = signal.butter(2, hp, btype="highpass", fs=FS, output="sos")
    low = signal.butter(4, lp, fs=FS, output="sos")
    return np.vstack([notch, high, low])


def filt(values, hp=0.1, lp=30):
    centered = values - np.median(values, axis=0)
    return signal.sosfiltfilt(sos(hp, lp), centered, axis=0)


def bounds(onset, window):
    start, stop = window
    first = int(np.ceil((onset + start) * FS - 1e-7))
    last = int(np.ceil((onset + stop) * FS - 1e-7))
    return first, last


def means(values, onsets, win=(0.25, 0.45)):
    if values.ndim == 1:
        values = values[:, None]
    result = np.full((len(onsets), values.shape[1]), np.nan)
    for i, onset in enumerate(onsets):
        start, stop = bounds(onset, win)
        if 0 <= start < stop <= len(values):
            result[i] = values[start:stop].mean(axis=0)
    return result


def mask_roi(values, guard=20):
    good = np.ones(len(values), bool)
    margin = int(guard * FS)
    good[:margin] = False
    good[-margin:] = False
    bad = []
    for start in range(0, len(values), 500):
        stop = min(start + 500, len(values))
        chunk = values[start:stop]
        span = np.max(np.ptp(chunk, axis=0))
        jump = len(chunk) > 1 and np.max(abs(np.diff(chunk, axis=0))) > 50
        if span > 200 or jump or not np.isfinite(chunk).all():
            left = max(0, start - margin)
            right = min(len(values), stop + margin)
            good[left:right] = False
            bad.append(start / FS)
    return good, np.asarray(bad)


def signal_for_ref(samples, channels):
    ref = np.empty(len(samples))
    for start in range(0, len(samples), 20000):
        stop = start + 20000
        chunk = np.asarray(samples[start:stop, channels], float)
        ref[start:stop] = chunk.mean(axis=1) * 0.1
    return ref
