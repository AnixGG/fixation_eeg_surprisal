"""Score the two paired surprisal comparisons on held-out readers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lmm import cv
from lmm.bootstrap import load_draws
from lmm.h1 import interval
from lmm.metrics import MACRO, POOLED, evaluate
from lmm.verify import TOLERANCE
from protocol.preflight import DEFAULT_DATA

from .fit import DEFAULT_OUT, HERE, load_plan, reference_checks


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def read_reduced(out, data, folds, main, plan, originals):
    frames = [originals]
    diagnostics = []
    columns = main["cross_validation"]["scaling"]["columns"]
    for fold in folds:
        held = fold["test_participant"]
        train, test, scales = cv.split_fold(data, fold, columns)
        for pair in plan["comparisons"]:
            name = pair["without"]
            tag = f"cv_{held}_{name}"
            record = json.loads((out / f"{tag}_fit.json").read_text())["fit"]
            if not record.get("converged"):
                raise ValueError(f"{tag}: missing or failed fit")
            if (
                record["participant"] != held
                or record["model"] != name
                or record["n_train"] != len(train)
            ):
                raise ValueError(f"{tag}: unexpected fit metadata")

            frame = read_table(out / f"{tag}_predictions.csv")
            original = originals["model"] == pair["with"]
            selected = originals[original & (originals["participant_id"] == held)]
            if not frame["model"].eq(name).all():
                raise ValueError(f"{tag}: unexpected model")
            for key in ["observation_id", "sentence_id", "participant_id", "fold", "observed"]:
                if not np.array_equal(frame[key], selected[key]):
                    raise ValueError(f"{tag}: inconsistent {key}")

            with np.load(out / f"{tag}_fit.npz") as fit:
                if not np.array_equal(fit["ids"], train["observation_id"]):
                    raise ValueError(f"{tag}: wrong training IDs")
                predicted = cv.design(test, plan["models"][name], scales) @ fit["beta"]
            np.testing.assert_allclose(
                frame["predicted"], predicted, rtol=0, atol=1e-12, err_msg=tag
            )
            frames.append(frame)
            diagnostics.append(record)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(diagnostics)


def check_h3_scores(h3_dir, points, samples, comparisons):
    metrics = read_table(h3_dir / "H3_metrics.csv").set_index(["model", "aggregation"])
    bootstrap = read_table(h3_dir / "H3_bootstrap_metrics.csv")
    for pair in comparisons:
        name = pair["with"]
        for method in [POOLED, MACRO]:
            for key in ["RMSE", "R2"]:
                old = metrics.at[(name, method), key]
                np.testing.assert_allclose(points[name][method][key], old, rtol=0, atol=1e-12)
                saved = bootstrap[f"{name}__{method}__{key}"]
                np.testing.assert_allclose(samples[name][method][key], saved, rtol=0, atol=1e-11)


def reader_differences(individual, pair):
    original = individual[pair["with"]].set_index("participant_id")
    reduced = individual[pair["without"]].set_index("participant_id")
    differences = original[["RMSE", "R2"]] - reduced[["RMSE", "R2"]]
    return differences.add_prefix("delta_").reset_index()


def compare(points, samples, plan, settings):
    differences = []
    draws = {"iteration": np.arange(settings["replications"])}
    for pair in plan["comparisons"]:
        name = pair["with"]
        reduced = pair["without"]
        for method in [POOLED, MACRO]:
            for key in ["RMSE", "R2"]:
                original = points[name][method][key]
                baseline = points[reduced][method][key]
                delta = original - baseline
                paired = samples[name][method][key] - samples[reduced][method][key]
                label = f"{name}_minus_{reduced}__{method}__{key}"
                draws[label] = paired
                ci = interval(label, delta, paired, settings, "ablation")
                if ci["status"] != "COMPLETED":
                    raise ValueError(ci["reason"])
                differences.append(
                    {
                        "role": pair["role"],
                        "with_surprisal": name,
                        "without_surprisal": reduced,
                        "aggregation": method,
                        "metric": key,
                        "with_value": original,
                        "without_value": baseline,
                        "delta": delta,
                        "unit": "microvolt" if key == "RMSE" else "R2_units",
                        "n": points[name][POOLED]["n"],
                        "participants": plan["participants"],
                        "confidence_level": ci["confidence_level"],
                        "method": ci["method"],
                        "CI95_low": ci["CI95_low"],
                        "CI95_high": ci["CI95_high"],
                        "successful": ci["successful"],
                        "requested": ci["requested"],
                    }
                )
    for name in samples:
        for method, metrics in samples[name].items():
            for key, series in metrics.items():
                draws[f"{name}__{method}__{key}"] = series
    return pd.DataFrame(differences), pd.DataFrame(draws)


def score_models(predictions, readers, draws, plan, settings, h3_dir):
    points = {}
    samples = {}
    individual = {}
    summaries = []
    checks = []
    for name in plan["models"]:
        frame = predictions[predictions["model"] == name]
        if len(frame) != plan["expected_n"] or not frame["observation_id"].is_unique:
            raise ValueError(f"{name}: missing or duplicate predictions")
        scores, per_reader, bootstrap, validation = evaluate(name, frame, readers, draws)
        points[name] = scores
        samples[name] = bootstrap
        individual[name] = per_reader
        checks.extend(validation)
        for method in [POOLED, MACRO]:
            summaries.append(
                {
                    "model": name,
                    "aggregation": method,
                    "n": len(frame),
                    "participants": len(readers),
                    "RMSE": scores[method]["RMSE"],
                    "R2": scores[method]["R2"],
                }
            )

    check_h3_scores(h3_dir, points, samples, plan["comparisons"])
    differences, bootstrap = compare(points, samples, plan, settings)
    tables = {
        "metrics.csv": pd.DataFrame(summaries),
        "per_participant.csv": pd.concat(individual.values(), ignore_index=True),
        "ablation_differences.csv": differences,
        "bootstrap_oof.csv": bootstrap,
        "metric_validation.csv": pd.DataFrame(checks).drop(columns="pass"),
    }
    for pair in plan["comparisons"]:
        name = pair["with"]
        tables[f"{name}_participant_differences.csv"] = reader_differences(individual, pair)
    return tables


def save_tables(out, tables):
    if any((out / name).exists() for name in tables):
        raise FileExistsError("Ablation scores already exist. Use --verify-only to check them.")
    for name, table in tables.items():
        table.to_csv(out / name, index=False, mode="x")


def verify_tables(out, tables):
    for name, table in tables.items():
        saved = read_table(out / name)
        pd.testing.assert_frame_equal(saved, table, rtol=0, atol=TOLERANCE)
        if name not in ("bootstrap_oof.csv", "oof_predictions.csv"):
            reference = read_table(HERE / name)
            pd.testing.assert_frame_equal(saved, reference, rtol=0, atol=TOLERANCE)


def run(path, h3_dir, out, verify_only):
    data, main, folds = cv.load_inputs(path)
    plan = load_plan(main)
    originals, checks = reference_checks(data, main, folds, plan, h3_dir)
    predictions, diagnostics = read_reduced(out, data, folds, main, plan, originals)
    readers = [fold["test_participant"] for fold in folds]
    draws = load_draws(data, main["inference"]["resampling_configuration"])
    settings = main["cross_validation"]["uncertainty"]
    tables = score_models(predictions, readers, draws, plan, settings, h3_dir)
    tables["oof_predictions.csv"] = predictions
    tables["cv_fit_diagnostics.csv"] = diagnostics
    if not verify_only:
        save_tables(out, tables)
    tables["archived_reference_checks.csv"] = checks
    verify_tables(out, tables)
    print(f"Verified {len(diagnostics)} reduced fits and {len(predictions)} predictions.")
    print(f"Checked both comparisons on {len(draws)} paired participant draws.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--h3", type=Path, default=cv.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.h3, args.out, args.verify_only)


if __name__ == "__main__":
    main()
