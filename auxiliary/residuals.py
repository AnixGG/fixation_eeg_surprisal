"""Conditional residual checks in chronological order within each recording."""

import numpy as np
import pandas as pd
from scipy import linalg, stats


def check_fitted(data, matrix, response, fit):
    readers, i = np.unique(data["participant_id"].astype(str), return_inverse=True)
    sentences, j = np.unique(data["sentence_id"].astype(str), return_inverse=True)
    counts = np.zeros((len(readers), len(sentences)))
    np.add.at(counts, (i, j), 1)
    reader_counts = np.diag(counts.sum(axis=1))
    sentence_counts = np.diag(counts.sum(axis=0))
    cross = np.block([[reader_counts, counts], [counts.T, sentence_counts]])

    reader_sd = np.repeat(np.sqrt(fit["vc"][0]), len(readers))
    sentence_sd = np.repeat(np.sqrt(fit["vc"][1]), len(sentences))
    scale = np.concatenate([reader_sd, sentence_sd])
    fixed = matrix @ fit["beta"]
    errors = response - fixed
    reader_sums = np.bincount(i, weights=errors)
    sentence_sums = np.bincount(j, weights=errors)
    totals = np.concatenate([reader_sums, sentence_sums])
    system = fit["residual_variance"] * np.eye(len(scale))
    system += scale[:, None] * cross * scale[None, :]
    effects = scale * linalg.solve(system, scale * totals, assume_a="pos")
    fitted = fixed + effects[i] + effects[len(readers) + j]
    error = np.max(abs(fitted - fit["fitted"]))
    if not error < 1e-9:
        raise ValueError(f"Conditional fitted values differ by {error}")
    np.testing.assert_array_equal(response - fit["fitted"], fit["residuals"])
    return error


def distribution(name, residuals):
    summary = {
        "model": name,
        "n": len(residuals),
        "residual_mean": residuals.mean(),
        "residual_SD": residuals.std(),
        "min": residuals.min(),
        "max": residuals.max(),
        "skewness": stats.skew(residuals, bias=False),
        "excess_kurtosis": stats.kurtosis(residuals, bias=False),
    }
    for q in [0.01, 0.05, 0.5, 0.95, 0.99]:
        summary[f"q{q}"] = np.quantile(residuals, q)
    return summary


def serial_dependence(name, data, residuals):
    rows = data[["participant_id", "run_id", "fixation_onset"]].copy()
    rows["residual"] = residuals
    records = []
    for (reader, run), group in rows.groupby(["participant_id", "run_id"]):
        ordered = group.sort_values("fixation_onset", kind="stable")
        errors = ordered["residual"].to_numpy()
        gaps = np.diff(ordered["fixation_onset"].to_numpy())
        correlation = None
        if len(errors) > 2:
            correlation = np.corrcoef(errors[:-1], errors[1:])[0, 1]
        records.append(
            {
                "model": name,
                "participant_id": reader,
                "run_id": run,
                "n": len(errors),
                "lag1_conditional_residual_correlation": correlation,
                "median_accepted_onset_gap_seconds": np.median(gaps) if len(gaps) else None,
                "residual_SD": errors.std(),
            }
        )
    return records


def residual_tables(designs, fits, response):
    summaries = []
    recording_stats = []
    for name, fit in fits.items():
        data, matrix = designs[name]
        y = data[response].to_numpy(dtype=float)
        error = check_fitted(data, np.ascontiguousarray(matrix), y, fit)
        print(f"{name}: maximum conditional fit error {error:.3g}")
        residuals = fit["residuals"]
        summaries.append(distribution(name, residuals))
        recording_stats.extend(serial_dependence(name, data, residuals))
    return {
        "residual_distribution.csv": pd.DataFrame(summaries),
        "residual_serial_dependence.csv": pd.DataFrame(recording_stats),
    }
