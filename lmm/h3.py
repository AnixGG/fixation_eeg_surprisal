"""Check the held-out predictions and calculate paired H3 intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from protocol.preflight import DEFAULT_DATA

from .bootstrap import load_draws
from .cv import DEFAULT_OUT, design, load_inputs, split_fold
from .fit import HERE
from .h1 import interval
from .metrics import MACRO, POOLED, evaluate
from .verify import TOLERANCE, compare_table


def check_fold(out, frame, info, fold, train, test, scales, names, response):
    held = fold["test_participant"]
    label = f"{held} {info.model}"
    if info.status != "COMPLETED" or not info.converged:
        raise ValueError(f"{label}: missing or unconverged fit")
    if info.train_participants != 15 or info.train_n != len(train) or info.test_n != len(test):
        raise ValueError(f"{label}: unexpected train or test size")
    if info.train_IDs_sha256 != fold["train_observation_ids_sha256"]:
        raise ValueError(f"{label}: unexpected training IDs")
    if info.test_IDs_sha256 != fold["test_observation_ids_sha256"]:
        raise ValueError(f"{label}: unexpected test IDs")
    if not info.training_only_scaling or json.loads(info.train_scaling) != scales:
        raise ValueError(f"{label}: unexpected training scales")
    if not info.all_random_effects_zero_at_prediction:
        raise ValueError(f"{label}: random intercepts used for prediction")

    if not frame["fold"].eq(fold["fold"]).all():
        raise ValueError(f"{label}: incorrect held-out fold")
    for key in ["observation_id", "participant_id", "sentence_id"]:
        if not np.array_equal(frame[key], test[key]):
            raise ValueError(f"{label}: wrong {key} or row order")
    np.testing.assert_allclose(frame["observed"], test[response], atol=1e-12, rtol=0, err_msg=label)

    path = out / f"cv_{held}_{info.model}_fit.npz"
    with np.load(path, allow_pickle=False) as fit:
        if not np.array_equal(fit["ids"], train["observation_id"]):
            raise ValueError(f"{label}: model fitted on different observations")
        fixed = design(test, names, scales) @ fit["beta"]
    np.testing.assert_allclose(frame["predicted"], fixed, atol=1e-12, rtol=0, err_msg=label)


def check_predictions(out, data, plan, folds, diagnostics, predictions):
    specs = plan["models"]["specifications"]
    response = plan["models"]["public_response"]
    columns = plan["cross_validation"]["scaling"]["columns"]
    readers = [fold["test_participant"] for fold in folds]
    expected = pd.MultiIndex.from_product([readers, list(specs)])
    observed = pd.MultiIndex.from_frame(diagnostics[["heldout_participant", "model"]])
    if not observed.equals(expected):
        raise ValueError("Missing or repeated fits, or wrong fold order")
    if len(predictions) != len(data) * len(specs):
        raise ValueError("Incomplete held-out predictions")
    if predictions.duplicated(["model", "observation_id"]).any():
        raise ValueError("Duplicate held-out predictions")

    groups = predictions.groupby(["participant_id", "model"], sort=False)
    for fold in folds:
        train, test, scales = split_fold(data, fold, columns)
        held = fold["test_participant"]
        records = diagnostics[diagnostics["heldout_participant"] == held]
        for info in records.itertuples():
            frame = groups.get_group((held, info.model))
            names = specs[info.model]
            check_fold(out, frame, info, fold, train, test, scales, names, response)


def paired_intervals(points, bootstrap, cv):
    rows = []
    for name in cv["model_comparison"]:
        if name == "BASE":
            continue
        for method in [POOLED, MACRO]:
            for key in cv["metrics"]["names"]:
                estimate = points[name][method][key] - points["BASE"][method][key]
                paired = bootstrap[name][method][key] - bootstrap["BASE"][method][key]
                row = interval("delta_" + key, estimate, paired, cv["uncertainty"], "H3")
                row["unit"] = "microvolt" if key == "RMSE" else "R2_units"
                row["model"] = name
                row["aggregation"] = method
                row["conditional_on_fitted_CV_models"] = True
                rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(4, "model", table.pop("model"))
    table.insert(5, "aggregation", table.pop("aggregation"))
    return table


def h3_tables(predictions, readers, draws, cv):
    points = {}
    bootstrap = {}
    metrics = []
    individual = []
    checks = []
    values = {"iteration": np.arange(len(draws))}
    for name in cv["model_comparison"]:
        frame = predictions[predictions["model"] == name]
        scores, per_reader, samples, validation = evaluate(name, frame, readers, draws)
        points[name] = scores
        bootstrap[name] = samples
        individual.append(per_reader)
        checks.extend(validation)
        for method in [POOLED, MACRO]:
            metrics.append(
                {
                    "model": name,
                    "aggregation": method,
                    "status": "COMPLETED",
                    **scores[method],
                }
            )
            for key, series in samples[method].items():
                values[f"{name}__{method}__{key}"] = series

    return {
        "H3_metrics.csv": pd.DataFrame(metrics),
        "H3_per_participant.csv": pd.concat(individual, ignore_index=True),
        "H3_differences.csv": paired_intervals(points, bootstrap, cv),
        "H3_metric_engine_validation.csv": pd.DataFrame(checks),
        "H3_bootstrap_metrics.csv": pd.DataFrame(values),
    }


def save_tables(out, tables):
    if any((out / name).exists() for name in tables):
        raise FileExistsError("H3 results already exist. Use --verify-only to check them.")
    for name, table in tables.items():
        table.to_csv(out / name, index=False, mode="x")


def verify_results(out, tables):
    differences = tables["H3_differences.csv"]
    blocked = differences[differences["status"] == "BLOCKED"]
    if not blocked.empty:
        raise RuntimeError("\n".join(blocked["reason"]))
    for name, table in tables.items():
        if name == "H3_bootstrap_metrics.csv":
            saved = pd.read_csv(out / name, float_precision="round_trip")
        else:
            saved = compare_table(out, name)
        pd.testing.assert_frame_equal(saved, table, rtol=0, atol=TOLERANCE)


def run(data_path, out, verify_only):
    data, plan, folds = load_inputs(data_path)
    readers = [fold["test_participant"] for fold in folds]
    draws = load_draws(data, plan["inference"]["resampling_configuration"])
    diagnostics = pd.read_csv(out / "cv_fit_diagnostics.csv")
    predictions = pd.read_csv(out / "oof_predictions.csv", keep_default_na=False)
    check_predictions(out, data, plan, folds, diagnostics, predictions)
    reference = pd.read_csv(HERE / "H3_fit_diagnostics.csv")
    pd.testing.assert_frame_equal(diagnostics[reference.columns], reference, rtol=0, atol=TOLERANCE)
    tables = h3_tables(predictions, readers, draws, plan["cross_validation"])
    if not verify_only:
        save_tables(out, tables)
    verify_results(out, tables)
    print(f"Verified {len(diagnostics)} fits and {len(predictions)} held-out predictions.")
    print(f"Checked pooled and macro scores, reader scores and {len(draws)} paired draws.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.out, args.verify_only)


if __name__ == "__main__":
    main()
