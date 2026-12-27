"""Compare two completed runs, including their local fit arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from protocol.preflight import ROOT

from .quality_check import (
    EXTRA,
    H1,
    H2,
    H3,
    POINTS,
    check_run,
    read_refits,
    save_report,
)
from .verify import TOLERANCE

TABLES = [
    H1 / "H1.csv",
    H2 / "H2.csv",
    EXTRA / "auxiliary_contrasts.csv",
    H3 / "H3_metrics.csv",
    H3 / "H3_per_participant.csv",
    H3 / "H3_differences.csv",
    H3 / "H3_bootstrap_metrics.csv",
]


def numeric_error(first, second, label):
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"{label}: different dimensions")
    np.testing.assert_allclose(left, right, rtol=0, atol=TOLERANCE, equal_nan=True, err_msg=label)
    differences = np.abs(left - right)
    return float(np.nanmax(differences, initial=0.0))


def fit_paths(root):
    paths = []
    for folder in [POINTS, EXTRA, H3]:
        for path in (root / folder).glob("*_fit.npz"):
            paths.append(path.relative_to(root))
    return sorted(paths)


def compare_fits(first, second, expected):
    paths = fit_paths(first)
    if len(paths) != expected or paths != fit_paths(second):
        raise ValueError("Missing or unexpected fit files")
    errors = {}
    for path in paths:
        left = first / path
        right = second / path
        if left.samefile(right):
            raise ValueError(f"{path}: both runs use the same file")
        with np.load(left) as a, np.load(right) as b:
            if set(a.files) != set(b.files):
                raise ValueError(f"{path}: different fit fields")
            np.testing.assert_array_equal(a["ids"], b["ids"], err_msg=str(path))
            for field in a.files:
                if field == "ids":
                    continue
                error = numeric_error(a[field], b[field], f"{path} {field}")
                errors[field] = max(errors.get(field, 0), error)
            ratio_a = a["vc"] / a["residual_variance"]
            ratio_b = b["vc"] / b["residual_variance"]
            error = numeric_error(ratio_a, ratio_b, f"{path} variance ratios")
            errors["lambda"] = max(errors.get("lambda", 0), error)
    return {"files": len(paths), "max_abs_error": max(errors.values()), "max_abs_by_field": errors}


def compare_refits(first, second):
    keys = ["iteration", "model"]
    a = read_refits(first).sort_values(keys, ignore_index=True)
    b = read_refits(second).sort_values(keys, ignore_index=True)
    identifiers = [*keys, "status", "n", "unique_original_participants", "fresh_cluster_copies"]
    pd.testing.assert_frame_equal(a[identifiers], b[identifiers], check_exact=True)
    valid = a["status"] == "success"
    errors = {}
    for field in ["beta_vector", "variance_ratios", "gradient"]:
        for name, group in a[valid].groupby("model"):
            left = group[field].map(json.loads).tolist()
            right = b.loc[group.index, field].map(json.loads).tolist()
            error = numeric_error(left, right, f"{name} {field}")
            errors[field] = max(errors.get(field, 0), error)
    for field in ["participant_variance", "sentence_variance", "residual_variance", "loglik"]:
        errors[field] = numeric_error(a[field], b[field], field)
    return {"fits": len(a), "max_abs_error": max(errors.values()), "max_abs_by_field": errors}


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare_predictions(first, second):
    path = H3 / "oof_predictions.csv"
    keys = ["model", "observation_id"]
    a = read_table(first / path).sort_values(keys, ignore_index=True)
    b = read_table(second / path).sort_values(keys, ignore_index=True)
    left = a.pop("predicted")
    right = b.pop("predicted")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    error = numeric_error(left, right, "Held-out predictions")
    return {"predictions": len(a), "max_abs_error": error}


def compare_tables(first, second):
    errors = {}
    for path in TABLES:
        left = read_table(first / path)
        right = read_table(second / path)
        if not left.columns.equals(right.columns) or left.shape != right.shape:
            raise ValueError(f"{path}: different table layouts")
        numeric = left.select_dtypes(include=np.number).columns
        labels = left.columns.difference(numeric)
        pd.testing.assert_frame_equal(left[labels], right[labels], check_exact=True, obj=path.name)
        errors[path.name] = numeric_error(left[numeric], right[numeric], path.name)
    return errors


def compare(first, second):
    if first.samefile(second):
        raise ValueError("Choose a separate repeat run")
    for path in [
        H1 / "bootstrap_fits.csv",
        EXTRA / "bootstrap_fits.csv",
        H3 / "oof_predictions.csv",
    ]:
        if (first / path).samefile(second / path):
            raise ValueError(f"{path}: both runs use the same file")
    original = check_run(first)
    repeat = check_run(second)
    if original["inputs"] != repeat["inputs"]:
        raise ValueError("Designs, observations or responses differ")
    expected = len(original["inputs"]) + original["cv_fits"]
    return {
        "status": "PASS",
        "absolute_numerical_tolerance": TOLERANCE,
        "identical_inputs_and_designs": True,
        "point_and_cv_fits": compare_fits(first, second, expected),
        "bootstrap": compare_refits(first, second),
        "held_out": compare_predictions(first, second),
        "max_abs_error_by_table": compare_tables(first, second),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("other", type=Path, help="Root of a second completed public run")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    report = compare(ROOT, args.other.resolve())
    save_report(report, args.save)


if __name__ == "__main__":
    main()
