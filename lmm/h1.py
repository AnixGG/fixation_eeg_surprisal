"""Calculate paired H1 intervals from the saved ML refits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from protocol.preflight import DEFAULT_DATA, load_for_analysis, read_json

from .bootstrap import load_draws
from .fit import HERE
from .verify import TOLERANCE, compare_table, verify


def check_draws(fits, names, draws, data):
    expected = pd.MultiIndex.from_product([range(len(draws)), names])
    actual = pd.MultiIndex.from_frame(fits[["iteration", "model"]])
    if not actual.equals(expected):
        raise ValueError("Missing or repeated refits, or unexpected draw order")
    counts = data.groupby("participant_id", sort=True).size().to_numpy()
    sizes = counts[draws].sum(axis=1)
    unique_readers = [len(set(draw)) for draw in draws]
    if not np.array_equal(fits["n"], np.repeat(sizes, len(names))):
        raise ValueError("Unexpected number of observations in a draw")
    expected_readers = np.repeat(unique_readers, len(names))
    if not np.array_equal(fits["unique_original_participants"], expected_readers):
        raise ValueError("Unexpected number of distinct readers in a draw")
    if not fits["fresh_cluster_copies"].eq(draws.shape[1]).all():
        raise ValueError("Missing reader copies")
    if not fits["status"].isin(["success", "failed"]).all():
        raise ValueError("Unknown refit status")
    failed = fits["status"] == "failed"
    if not failed.any():
        return
    if "reason" not in fits or fits.loc[failed, "reason"].isna().any():
        raise ValueError("Missing failure reason")


def summarize(name, records, requested):
    success = records["status"] == "success"
    valid = records[success]
    readers = records["unique_original_participants"]
    reasons = {}
    if not success.all():
        reasons = records.loc[~success, "reason"].value_counts().to_dict()
    summary = {
        "model": name,
        "planned": requested,
        "recorded": len(records),
        "successful": len(valid),
        "failed": len(records) - len(valid),
        "exact_zero_any_variance": 0 if valid.empty else valid["exact_zero_variance"].sum(),
        "near_boundary_any_ratio": 0 if valid.empty else valid["boundary_variance"].sum(),
        "with_warning": valid["warnings"].ne("[]").sum(),
        "unique_original_participants_min": readers.min(),
        "unique_original_participants_median": readers.median(),
        "failure_reasons": json.dumps(reasons),
    }
    for key in ["participant_variance", "sentence_variance", "residual_variance"]:
        summary[key + "_min"] = np.nan if valid.empty else valid[key].min()
        summary[key + "_max"] = np.nan if valid.empty else valid[key].max()
    return summary


def surprisal_draws(records, predictors):
    index = predictors.index("surprisal") + 1
    values = np.full(len(records), np.nan)
    valid = records[records["status"] == "success"]
    for row in valid.itertuples():
        beta = json.loads(row.beta_vector)
        if len(beta) != len(predictors) + 1 or not np.isfinite(beta).all():
            raise ValueError(f"{row.model}: invalid coefficients in draw {row.iteration}")
        values[row.iteration] = beta[index]
    return values


def interval(label, point, values, settings, section, info=None):
    requested = settings["replications"]
    if values.shape != (requested,):
        raise ValueError(f"{label}: expected {requested} draw slots")
    valid = values[np.isfinite(values)]
    row = {
        "section": section,
        "estimand": label,
        "estimate": point,
        "unit": "microvolt_per_fixed_surprisal_SD",
    }
    if info is not None:
        row.update(model=info.name, n=info.n, participants=info.participants)
    row["confidence_level"] = settings["confidence_level"]
    row["method"] = "percentile_linear_quantile"
    if len(valid) < settings["min_success_replicates"]:
        row.update(status="BLOCKED", successful=len(valid), requested=requested)
        row["reason"] = f"Only {len(valid)}/{requested} successful draws for {label}"
        return row

    method = settings["quantile_interpolation"]
    low, high = np.quantile(valid, settings["quantiles"], method=method)
    row.update(CI95_low=low, CI95_high=high, successful=len(valid), requested=requested)
    row["status"] = "COMPLETED"
    return row


def h1_tables(fits, coefficients, diagnostics, plan):
    inference = plan["inference"]
    settings = inference["resampling_configuration"]
    critical = inference["additional_Wald_CI"]["z_critical"]
    surprisal = coefficients[coefficients["estimand"] == "surprisal_z"]
    points = surprisal.set_index("model")
    info = diagnostics.set_index("model")
    summaries = []
    intervals = []
    draws = {}
    for name, predictors in plan["models"]["specifications"].items():
        records = fits[fits["model"] == name]
        summaries.append(summarize(name, records, settings["replications"]))
        draws[name] = surprisal_draws(records, predictors)
        estimate = points.at[name, "estimate"]
        se = points.at[name, "SE"]
        row = interval("beta_" + name, estimate, draws[name], settings, "H1", info.loc[name])
        row["SE"] = se
        row["Wald95_low"] = estimate - critical * se
        row["Wald95_high"] = estimate + critical * se
        row["Wald_status"] = "COMPLETED"
        intervals.append(row)

        if name == "BASE":
            continue
        change = estimate - points.at["BASE", "estimate"]
        paired = draws[name] - draws["BASE"]
        delta = interval("delta_" + name, change, paired, settings, "H1", info.loc[name])
        intervals.append(delta)

    return pd.DataFrame(intervals), pd.DataFrame(summaries)


def save_tables(out, intervals, summary):
    if (out / "H1.csv").exists() or (out / "bootstrap_summary.csv").exists():
        raise FileExistsError("H1 results already exist. Use --verify-only to check them.")
    intervals.to_csv(out / "H1.csv", index=False, mode="x")
    summary.to_csv(out / "bootstrap_summary.csv", index=False, mode="x")


def load_refits(data, points, bootstrap):
    designs = load_for_analysis(data)
    coefficients, diagnostics = verify(points)
    plan = read_json("plan.json")
    settings = plan["inference"]["resampling_configuration"]
    base = designs["BASE"][0]
    draws = load_draws(base, settings)
    checks = compare_table(bootstrap, "bootstrap_engine_validation.csv")
    if not checks["pass"].all():
        raise ValueError("Bootstrap engine validation failed")

    fits = pd.read_csv(bootstrap / "bootstrap_fits.csv")
    names = list(plan["models"]["specifications"])
    check_draws(fits, names, draws, base)
    return fits, coefficients, diagnostics, plan


def verify_tables(out, intervals, tables):
    blocked = intervals[intervals["status"] == "BLOCKED"]
    if not blocked.empty:
        raise RuntimeError("\n".join(blocked["reason"]))

    for name, table in tables.items():
        saved = compare_table(out, name)
        pd.testing.assert_frame_equal(saved, table, rtol=0, atol=TOLERANCE)


def run(data, points, out, verify_only):
    fits, coefficients, diagnostics, plan = load_refits(data, points, out)
    intervals, summary = h1_tables(fits, coefficients, diagnostics, plan)
    if not verify_only:
        save_tables(out, intervals, summary)
    verify_tables(out, intervals, {"H1.csv": intervals, "bootstrap_summary.csv": summary})
    print(f"Verified {len(fits)} refit records and {len(intervals)} H1 intervals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--points", type=Path, default=HERE / "generated")
    parser.add_argument("--out", type=Path, default=HERE / "generated_h1")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.points, args.out, args.verify_only)


if __name__ == "__main__":
    main()
