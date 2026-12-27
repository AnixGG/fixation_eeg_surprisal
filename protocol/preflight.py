import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "dataset/generated/analysis_dataset.csv"


def read_json(name):
    return json.loads((HERE / name).read_text())


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")


def read_data(path):
    checksums = read_json("checksums.json")
    for name, digest in checksums["files"].items():
        check_file(ROOT / name, digest)

    summary = json.loads((ROOT / "dataset/summary.json").read_text())
    check_file(path, summary["analysis_dataset_sha256"])
    data = pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")
    ids = data["observation_id"]
    wrong_size = len(data) != summary["observations"]
    if wrong_size or ids.isna().any() or not ids.is_unique:
        raise ValueError("Missing or repeated observation IDs")
    return data


def values(data, key):
    result = data[key].to_numpy(dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite values in {key}")
    return result


def scale_predictors(data, scales, names):
    predictors = pd.DataFrame(index=data.index)
    for name in names:
        scale = scales[name]
        column = values(data, name)
        if scale["transform"] == "log1p":
            if (column < 0).any():
                raise ValueError(f"Negative values in {name}")
            column = np.log1p(column)
        elif scale["transform"] != "identity":
            raise ValueError(f"Unknown transform for {name}")
        if scale["sd"] <= 0:
            raise ValueError(f"Invalid SD for {name}")
        centered = column - scale["mean"]
        predictors[name] = centered / scale["sd"]
    return predictors


def build_designs(data, plan, scales):
    specs = plan["models"]["specifications"]
    previous = plan["auxiliary"]["previous_word"]
    predictors = scale_predictors(data, scales, specs["FULL"])
    predictors.insert(0, "intercept", 1.0)
    designs = {}
    for model, names in specs.items():
        columns = ["intercept", *names]
        matrix = predictors[columns].to_numpy()
        designs[model] = (data, matrix)

    base = designs["BASE"][1]
    duration = values(data, "current_fixation_duration")
    long_fix = duration >= plan["auxiliary"]["long_from_seconds"]
    interaction = predictors["surprisal"] * long_fix
    duration_matrix = np.column_stack([base, long_fix, interaction])
    designs["duration_interaction"] = (data, duration_matrix)

    available = data["previous_word_available"]
    expected = values(data, "word_id") > 1
    if not np.array_equal(available, expected):
        raise ValueError("Unexpected previous word selection")
    lag_data = data.loc[available]
    lag_base = base[available]
    lag_predictors = scale_predictors(lag_data, scales, previous)
    lag_extended = np.column_stack([lag_base, lag_predictors])
    designs["previous_word_BASE"] = (lag_data, lag_base)
    designs["previous_word_EXTENDED"] = (lag_data, lag_extended)
    return designs


def check_designs(designs):
    reference = read_json("design_preflight.json")
    if list(designs) != [item["model"] for item in reference]:
        raise ValueError("Model list differs from the analysis plan")
    for item in reference:
        model = item["model"]
        data, matrix = designs[model]
        if matrix.shape != (item["n"], item["fixed_columns"]):
            raise ValueError(f"{model}: unexpected matrix size")
        ids = sorted(data["observation_id"])
        encoded_ids = "\n".join(ids).encode()
        digest = hashlib.sha256(encoded_ids).hexdigest()
        participants = data["participant_id"].nunique()
        if digest != item["observation_ids_sha256"] or participants != item["participants"]:
            raise ValueError(f"{model}: different observations")
        rank = np.linalg.matrix_rank(matrix)
        if rank != item["fixed_rank"] or rank != matrix.shape[1]:
            raise ValueError(f"{model}: unexpected rank")
        condition = np.linalg.cond(matrix)
        same_condition = np.isclose(condition, item["condition_number"], atol=1e-12, rtol=0)
        if not same_condition:
            raise ValueError(f"{model}: unexpected condition number {condition}")
        print(f"{model}: n={len(data)}, rank={rank}, condition={condition:.6f}")


def load_for_analysis(path=DEFAULT_DATA):
    data = read_data(path)
    plan = read_json("plan.json")
    scales = read_json("main_scales.json")
    values(data, plan["models"]["public_response"])
    designs = build_designs(data, plan, scales)
    check_designs(designs)
    return designs


def main():
    parser = argparse.ArgumentParser(description="Check model inputs without fitting models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    load_for_analysis(args.data)
    print("Preflight passed")


if __name__ == "__main__":
    main()
