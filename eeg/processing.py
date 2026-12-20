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
    changed = np.diff(values) != 0
    changes = np.flatnonzero(changed) + 1
    edges = np.r_[0, changes, len(values)]
    lengths = np.diff(edges)
    longest = np.argmax(lengths)
    return int(lengths[longest]), int(edges[longest])


def channel_checks(samples, participant):
    samples_20hz = np.asarray(samples[::25], float) * 0.1
    sd = np.std(samples_20hz, axis=0)
    log_sd = np.log10(np.maximum(sd, 1e-12))
    median = np.median(log_sd)
    deviations = abs(log_sd - median)
    mad = 1.4826 * np.median(deviations)
    rows = []
    for channel_idx in range(128):
        values = np.asarray(samples[:, channel_idx], float) * 0.1
        plateau_samples, plateau_start = longest_same(values)
        chunk_end = len(values) // 2500 * 2500
        chunks = values[:chunk_end].reshape(-1, 2500)
        ranges_uv = np.ptp(chunks, axis=1)
        flat = int(np.sum(ranges_uv < 0.5))
        missing = int(np.sum(~np.isfinite(values)))
        plateau_s = plateau_samples / FS
        bad = missing > 0 or plateau_s >= 5 or flat > 0
        if bad:
            action = "excluded, no interpolation"
        else:
            action = "retained; variance flags require review"

        rows.append(
            {
                "participant": participant,
                "channel": f"E{channel_idx + 1}",
                "nonfinite_count": missing,
                "longest_exact_plateau_s": plateau_s,
                "plateau_start_s": plateau_start / FS,
                "plateau_value_uv": values[plateau_start],
                "flat_5s_windows": flat,
                "sd_20hz_decimated_uv": sd[channel_idx],
                "log_sd_robust_z": (log_sd[channel_idx] - median) / mad,
                "technical_bad": bad,
                "ROI": channel_idx in RI,
                "action": action,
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
    filters = sos(hp, lp)
    return signal.sosfiltfilt(filters, centered, axis=0)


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
    valid = np.ones(len(values), bool)
    margin = int(guard * FS)
    valid[:margin] = False
    valid[-margin:] = False
    bad_starts_s = []
    for start in range(0, len(values), 500):
        stop = min(start + 500, len(values))
        chunk = values[start:stop]
        channel_ranges = np.ptp(chunk, axis=0)
        range_uv = np.max(channel_ranges)
        jump = False
        if len(chunk) > 1:
            changes = np.diff(chunk, axis=0)
            jump = np.max(abs(changes)) > 50
        has_missing = not np.isfinite(chunk).all()
        if range_uv > 200 or jump or has_missing:
            left = max(0, start - margin)
            right = min(len(values), stop + margin)
            valid[left:right] = False
            bad_starts_s.append(start / FS)
    return valid, np.asarray(bad_starts_s)


def signal_for_ref(samples, channels):
    ref = np.empty(len(samples))
    for start in range(0, len(samples), 20000):
        stop = start + 20000
        chunk = np.asarray(samples[start:stop, channels], float)
        ref[start:stop] = chunk.mean(axis=1) * 0.1
    return ref
