"""Fit the three supplementary models and repeat the participant draws."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from lmm import bootstrap
from lmm.fit import fit_models
from protocol.preflight import DEFAULT_DATA, load_for_analysis, read_json

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "generated"
DURATION = "duration_interaction"
LAG_BASE = "previous_word_BASE"
LAG_EXTENDED = "previous_word_EXTENDED"


def specifications(plan):
    base = plan["models"]["specifications"]["BASE"]
    previous = plan["auxiliary"]["previous_word"]
    terms = [f"{name}_z" for name in base]
    lag_terms = [f"{name}_z" for name in previous]
    columns = {
        DURATION: terms + ["long_fixation", "surprisal_z:long_fixation"],
        LAG_BASE: terms,
        LAG_EXTENDED: terms + lag_terms,
    }
    formulas = {}
    for name, names in columns.items():
        formulas[name] = "EEG_response ~ " + " + ".join(names)
    models = {
        "specifications": columns,
        "formulas": formulas,
        "fit": plan["models"]["fit"],
        "public_response": plan["models"]["public_response"],
    }
    return models


def check_designs(designs, plan):
    data, base = designs["BASE"]
    duration_data, duration = designs[DURATION]
    lag_data, lag_base = designs[LAG_BASE]
    extended_data, extended = designs[LAG_EXTENDED]
    if not duration_data.equals(data) or not np.array_equal(duration[:, :-2], base):
        raise ValueError("Duration rows or predictors differ from BASE")
    threshold = plan["auxiliary"]["long_from_seconds"]
    long_fix = data["current_fixation_duration"].to_numpy() >= threshold
    if not np.array_equal(long_fix, duration[:, -2]):
        raise ValueError("Unexpected duration indicator")
    if not np.array_equal(base[:, 1] * long_fix, duration[:, -1]):
        raise ValueError("Unexpected surprisal interaction")

    available = data["word_id"] > 1
    if not lag_data.equals(data[available]) or not lag_data.equals(extended_data):
        raise ValueError("Previous-word models must use the same non-initial words")
    if not np.array_equal(lag_data["previous_word_id"], lag_data["word_id"] - 1):
        raise ValueError("Wrong previous word position")
    if not np.array_equal(lag_base, base[available]) or not np.array_equal(
        lag_base, extended[:, : base.shape[1]]
    ):
        raise ValueError("Previous-word models must preserve BASE predictors")
    return long_fix


def duration_counts(data, long_fix):
    groups = data[["participant_id"]].copy()
    groups["duration_group"] = np.where(long_fix, "long", "short")
    counts = groups.groupby(["duration_group", "participant_id"]).size()
    return counts.reset_index(name="n")


def save_counts(out, counts):
    out.mkdir(parents=True, exist_ok=False)
    counts.to_csv(out / "duration_group_counts.csv", index=False)


def run(data_path, out, jobs):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    designs = load_for_analysis(data_path)
    plan = read_json("plan.json")
    models = specifications(plan)
    columns = models["specifications"]
    long_fix = check_designs(designs, plan)
    data = designs["BASE"][0]
    draws = bootstrap.load_draws(data, plan["inference"]["resampling_configuration"])
    counts = duration_counts(data, long_fix)
    save_counts(out, counts)
    fit_models(designs, models, columns, out)
    caches, starts = bootstrap.prepare_models(designs, models, out)
    checks = []
    for name, terms in columns.items():
        print(f"Checking {name} on draw 0", flush=True)
        check = bootstrap.check_refit(name, designs[name], caches[name], draws[0], 0, models, terms)
        checks.append(check)
    checks = pd.DataFrame(checks)
    bootstrap.save_checks(out, checks)
    if not checks["pass"].all():
        raise RuntimeError("Cached ML disagrees with explicit cluster copies")
    fits = bootstrap.refit_models(caches, draws, starts, jobs)
    bootstrap.save_fits(out, fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.out, args.jobs)


if __name__ == "__main__":
    main()
