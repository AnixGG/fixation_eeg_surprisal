"""Estimate supplementary contrasts and check them against the archived tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lmm import bootstrap, h1, verify
from protocol.preflight import DEFAULT_DATA, load_for_analysis, read_json

from .fit import (
    DEFAULT_OUT,
    DURATION,
    HERE,
    LAG_BASE,
    LAG_EXTENDED,
    check_designs,
    specifications,
)
from .residuals import residual_tables


def read_table(folder, name):
    return pd.read_csv(folder / name, float_precision="round_trip")


def load_points(designs, points, out, terms):
    verify.verify(points)
    info = read_table(out, "model_diagnostics.csv")
    coefficients = read_table(out, "coefficients.csv")
    if info["model"].tolist() != list(terms) or not info["converged"].all():
        raise ValueError("Missing or unconverged auxiliary model")
    for row in info.itertuples():
        table = coefficients[coefficients["model"] == row.model]
        if table["estimand"].tolist() != ["Intercept", *terms[row.model]]:
            raise ValueError(f"{row.model}: unexpected coefficient order")
        verify.check_fit(out / f"{row.model}_fit.npz", row, table)

    fits = {}
    for name, (data, _) in designs.items():
        folder = out if name in terms else points
        with np.load(folder / f"{name}_fit.npz") as fit:
            np.testing.assert_array_equal(fit["ids"], data["observation_id"])
            fits[name] = dict(fit)
    return fits, info.set_index("model")


def draw_coefficients(records, width):
    values = np.full((len(records), width), np.nan)
    valid = records[records["status"] == "success"]
    for row in valid.itertuples():
        beta = json.loads(row.beta_vector)
        if len(beta) != width or not np.isfinite(beta).all():
            raise ValueError(f"{row.model}: invalid coefficients in draw {row.iteration}")
        values[row.iteration] = beta
    return values


def load_draws(designs, plan, terms, main_dir, out):
    settings = plan["inference"]["resampling_configuration"]
    base = designs["BASE"][0]
    draws = bootstrap.load_draws(base, settings)
    checks = verify.compare_table(main_dir, "bootstrap_engine_validation.csv")
    extra_checks = read_table(out, "bootstrap_engine_validation.csv")
    if not checks["pass"].all() or not extra_checks["pass"].all():
        raise ValueError("Bootstrap engine validation failed")

    models = plan["models"]["specifications"]
    main = pd.read_csv(main_dir / "bootstrap_fits.csv")
    h1.check_draws(main, list(models), draws, base)
    base_records = main[main["model"] == "BASE"]
    values = {"BASE": draw_coefficients(base_records, len(models["BASE"]) + 1)}
    extra = pd.read_csv(out / "bootstrap_fits.csv")
    if set(extra["model"]) != set(terms):
        raise ValueError("Unexpected auxiliary refits")
    summaries = []
    for name, columns in terms.items():
        records = extra[extra["model"] == name]
        h1.check_draws(records, [name], draws, designs[name][0])
        values[name] = draw_coefficients(records, len(columns) + 1)
        summaries.append(h1.summarize(name, records, settings["replications"]))
    return values, pd.DataFrame(summaries)


def add_wald(row, se, critical):
    row["SE"] = se
    row["Wald95_low"] = row["estimate"] - critical * se
    row["Wald95_high"] = row["estimate"] + critical * se
    row["Wald_status"] = "COMPLETED" if np.isfinite(se) and se >= 0 else "NOT_ESTIMABLE"


def coefficient_table(fits, draws, info, terms, settings, critical):
    rows = []
    for name, columns in terms.items():
        for j, term in enumerate(["Intercept", *columns]):
            point = fits[name]["beta"][j]
            values = draws[name][:, j]
            row = h1.interval(term, point, values, settings, "coefficient", info.loc[name])
            if term != "surprisal_z":
                row["unit"] = "microvolt_per_predictor_scale"
            add_wald(row, fits[name]["SE"][j], critical)
            rows.append(row)
    return pd.DataFrame(rows)


def duration_contrasts(fit, draws, terms, settings, critical):
    columns = ["Intercept", *terms]
    short = np.zeros(len(columns))
    short[columns.index("surprisal_z")] = 1
    difference = np.zeros(len(columns))
    difference[columns.index("surprisal_z:long_fixation")] = 1
    weights = {
        "short_slope": short,
        "long_minus_short": difference,
        "long_slope": short + difference,
    }
    rows = []
    for label, weight in weights.items():
        point = weight @ fit["beta"]
        values = draws @ weight
        row = h1.interval(label, point, values, settings, "aux_duration")
        variance = weight @ fit["covariance"] @ weight
        se = np.sqrt(variance) if variance >= 0 else np.nan
        add_wald(row, se, critical)
        rows.append(row)
    return rows


def previous_word_contrasts(fits, draws, settings):
    pairs = [
        ("selection_previous_word", LAG_BASE, "BASE"),
        ("covariate_previous_word", LAG_EXTENDED, LAG_BASE),
    ]
    rows = []
    for label, extended, base in pairs:
        point = fits[extended]["beta"][1] - fits[base]["beta"][1]
        values = draws[extended][:, 1] - draws[base][:, 1]
        rows.append(h1.interval(label, point, values, settings, "aux_lag"))
    return rows


def save_tables(out, tables):
    for name in tables:
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists. Use --verify-only to check it.")
    for name, table in tables.items():
        table.to_csv(out / name, index=False, mode="x")


def verify_tables(out, tables):
    for name in ["coefficients_all.csv", "auxiliary_contrasts.csv"]:
        table = tables[name]
        blocked = table[table["status"] == "BLOCKED"]
        if not blocked.empty:
            raise RuntimeError("\n".join(blocked["reason"]))
    for name in [
        "model_diagnostics.csv",
        "duration_group_counts.csv",
        "bootstrap_engine_validation.csv",
    ]:
        expected = read_table(HERE, name)
        saved = read_table(out, name)
        pd.testing.assert_frame_equal(saved, expected, rtol=0, atol=verify.TOLERANCE, obj=name)
    for name, table in tables.items():
        saved = read_table(out, name)
        expected = read_table(HERE, name)
        pd.testing.assert_frame_equal(saved, expected, rtol=0, atol=verify.TOLERANCE, obj=name)
        pd.testing.assert_frame_equal(saved, table, rtol=0, atol=verify.TOLERANCE, obj=name)


def run(data, points, main_dir, out, verify_only):
    designs = load_for_analysis(data)
    plan = read_json("plan.json")
    check_designs(designs, plan)
    terms = specifications(plan)["specifications"]
    settings = plan["inference"]["resampling_configuration"]
    critical = plan["inference"]["additional_Wald_CI"]["z_critical"]
    fits, info = load_points(designs, points, out, terms)
    draws, summary = load_draws(designs, plan, terms, main_dir, out)
    coefficients = coefficient_table(fits, draws, info, terms, settings, critical)
    duration = duration_contrasts(
        fits[DURATION], draws[DURATION], terms[DURATION], settings, critical
    )
    previous = previous_word_contrasts(fits, draws, settings)
    contrasts = pd.DataFrame(duration + previous)
    duration_rows = contrasts["section"] == "aux_duration"
    sample_size = len(fits[DURATION]["ids"])
    contrasts.insert(4, "n", np.where(duration_rows, sample_size, np.nan))
    tables = {
        "coefficients_all.csv": coefficients,
        "auxiliary_contrasts.csv": contrasts,
        "bootstrap_summary.csv": summary,
    }
    tables.update(residual_tables(designs, fits, plan["models"]["public_response"]))
    if not verify_only:
        save_tables(out, tables)
    verify_tables(out, tables)
    print(f"Verified {len(contrasts)} supplementary contrasts and all reference tables.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--points", type=Path, default=verify.HERE / "generated")
    parser.add_argument("--bootstrap", type=Path, default=verify.HERE / "generated_h1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.points, args.bootstrap, args.out, args.verify_only)


if __name__ == "__main__":
    main()
