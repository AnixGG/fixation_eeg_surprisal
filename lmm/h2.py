"""Compare the three single-predictor shifts on paired participant draws."""

import argparse
from pathlib import Path

import pandas as pd

from protocol.preflight import DEFAULT_DATA

from .fit import HERE
from .h1 import interval, load_refits, surprisal_draws, verify_tables

RANK_FILE = "H2_descriptive_absolute_shift_rank.csv"


def rank_shifts(points, names):
    shifts = points.loc[names] - points.at["BASE"]
    ranking = shifts.reset_index(name="signed_delta")
    ranking["absolute_point_delta"] = ranking["signed_delta"].abs()
    ranking["interpretation"] = (
        "descriptive point magnitude only; inferential comparisons are frozen signed contrasts"
    )
    return ranking.sort_values(
        "absolute_point_delta", ascending=False, kind="stable", ignore_index=True
    )


def h2_tables(fits, coefficients, plan):
    inference = plan["inference"]
    settings = inference["resampling_configuration"]
    surprisal = coefficients[coefficients["estimand"] == "surprisal_z"]
    points = surprisal.set_index("model")["estimate"]

    draws = {}
    for name, predictors in plan["models"]["specifications"].items():
        if name in ("BASE", "FULL"):
            continue
        records = fits[fits["model"] == name]
        draws[name] = surprisal_draws(records, predictors)

    comparisons = []
    for contrast in inference["H2_contrasts"]:
        first, second = contrast["required_models"]
        estimate = points.at[first] - points.at[second]
        paired = draws[first] - draws[second]
        row = interval(contrast["id"], estimate, paired, settings, "H2")
        comparisons.append(row)

    ranking = rank_shifts(points, list(draws))
    return pd.DataFrame(comparisons), ranking


def save_tables(out, comparisons, ranking):
    out.mkdir(parents=True, exist_ok=False)
    comparisons.to_csv(out / "H2.csv", index=False)
    ranking.to_csv(out / RANK_FILE, index=False)


def run(data, points, bootstrap, out, verify_only):
    if not verify_only and out.exists():
        raise FileExistsError("Choose a new --out directory or use --verify-only")
    fits, coefficients, _, plan = load_refits(data, points, bootstrap)
    comparisons, ranking = h2_tables(fits, coefficients, plan)
    if not verify_only:
        save_tables(out, comparisons, ranking)
    verify_tables(out, comparisons, {"H2.csv": comparisons, RANK_FILE: ranking})
    print(f"Verified {len(comparisons)} paired H2 intervals and the descriptive ranking.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--points", type=Path, default=HERE / "generated")
    parser.add_argument("--bootstrap", type=Path, default=HERE / "generated_h1")
    parser.add_argument("--out", type=Path, default=HERE / "generated_h2")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.points, args.bootstrap, args.out, args.verify_only)


if __name__ == "__main__":
    main()
