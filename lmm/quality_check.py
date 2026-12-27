"""Check the saved models, participant draws, contrasts and predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auxiliary import score
from protocol import preflight

from . import bootstrap, h1, h2, h3
from .fit import HERE, check_inputs

DATA = Path("dataset/generated/analysis_dataset.csv")
POINTS = Path("lmm/generated")
H1 = Path("lmm/generated_h1")
H2 = Path("lmm/generated_h2")
H3 = Path("lmm/generated_h3")
EXTRA = Path("auxiliary/generated")


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_inputs_on_disk(root):
    checksums = preflight.HERE / "checksums.json"
    preflight.check_file(root / "protocol/checksums.json", file_hash(checksums))
    expected = preflight.read_json("checksums.json")["files"]
    for name, digest in expected.items():
        preflight.check_file(root / name, digest)
    summary = json.loads((root / "dataset/summary.json").read_text())
    preflight.check_file(root / DATA, summary["analysis_dataset_sha256"])


def snapshot(root):
    paths = [root / DATA, root / "dataset/summary.json", root / "eeg/processing.json"]
    for folder in ["protocol", "lmm", "auxiliary"]:
        for path in (root / folder).iterdir():
            if path.is_file() and path.suffix in {".json", ".csv", ".py", ".png"}:
                paths.append(path)
    for folder in [POINTS, H1, H2, H3, EXTRA]:
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing results in {directory}")
        paths.extend(path for path in directory.iterdir() if path.is_file())
    files = {}
    for path in paths:
        info = path.stat()
        files[path] = (info.st_size, info.st_mtime_ns, file_hash(path))
    return files


def design_hash(rows, matrix, response):
    digest = hashlib.sha256()
    for name in ["observation_id", "participant_id", "sentence_id", "run_id"]:
        values = rows[name].astype(str)
        digest.update(("\n".join(values) + "\n").encode())
    for values in [rows["fixation_onset"], rows[response], matrix]:
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()


def check_designs(designs, response):
    report = json.loads((HERE / "quality_checks.json").read_text())
    reference = report["inputs"]
    if set(reference) != set(designs):
        raise ValueError("Model designs differ from the analysis plan")
    inputs = {}
    for name, (rows, matrix) in designs.items():
        inputs[name] = {
            "rows": len(rows),
            "participants": rows["participant_id"].nunique(),
            "design_and_response_sha256": design_hash(rows, matrix, response),
        }
        if inputs[name] != reference[name]:
            raise ValueError(f"{name}: ordered design or response differs from the archive")
    return inputs


def read_refits(root):
    tables = []
    for folder in [H1, EXTRA]:
        path = root / folder / "bootstrap_fits.csv"
        tables.append(pd.read_csv(path, float_precision="round_trip"))
    return pd.concat(tables, ignore_index=True)


def check_parameters(name, valid, size):
    columns = ["participant_variance", "sentence_variance", "residual_variance"]
    variances = valid[columns].to_numpy()
    if not np.isfinite(variances).all() or (variances < 0).any():
        raise ValueError(f"{name}: invalid bootstrap variance")
    if not np.isfinite(valid["loglik"]).all():
        raise ValueError(f"{name}: invalid bootstrap likelihood")
    for row in valid.itertuples():
        fields = [(row.beta_vector, size), (row.gradient, 2), (row.variance_ratios, 2)]
        for value, width in fields:
            vector = np.asarray(json.loads(value), dtype=float)
            if vector.shape != (width,) or not np.isfinite(vector).all():
                raise ValueError(f"{name}: invalid parameter vector in draw {row.iteration}")


def check_refits(records, designs, draws):
    if set(records["model"]) != set(designs):
        raise ValueError("Unexpected bootstrap models")
    successes = {}
    for name, (rows, matrix) in designs.items():
        group = records[records["model"] == name]
        h1.check_draws(group, [name], draws, rows)
        valid = group[group["status"] == "success"]
        successes[name] = len(valid)
        check_parameters(name, valid, matrix.shape[1])
    return successes


def check_run(root):
    before = snapshot(root)
    check_inputs_on_disk(root)
    path = root / DATA
    designs = preflight.load_for_analysis(path)
    plan = preflight.read_json("plan.json")
    check_inputs(designs, plan["models"])
    response = plan["models"]["public_response"]
    inputs = check_designs(designs, response)
    settings = plan["inference"]["resampling_configuration"]
    draws = bootstrap.load_draws(designs["BASE"][0], settings)
    refits = read_refits(root)
    successes = check_refits(refits, designs, draws)
    h1.run(path, root / POINTS, root / H1, verify_only=True)
    h2.run(path, root / POINTS, root / H1, root / H2, verify_only=True)
    score.run(path, root / POINTS, root / H1, root / EXTRA, verify_only=True)
    h3.run(path, root / H3, verify_only=True)

    predictions = pd.read_csv(root / H3 / "oof_predictions.csv")
    diagnostics = pd.read_csv(root / H3 / "cv_fit_diagnostics.csv")
    check_inputs_on_disk(root)
    if snapshot(root) != before:
        raise ValueError("Public inputs, references or saved results changed during verification")
    return {
        "status": "PASS",
        "inputs": inputs,
        "participant_draws": len(draws),
        "bootstrap_fits": len(refits),
        "successful_by_model": successes,
        "folds": predictions["fold"].nunique(),
        "cv_fits": len(diagnostics),
        "held_out_predictions": len(predictions),
        "public_files_unchanged_during_check": True,
    }


def save_report(report, path):
    text = json.dumps(report, indent=2, allow_nan=False)
    if path is not None:
        with path.open("x") as file:
            file.write(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    report = check_run(preflight.ROOT)
    save_report(report, args.save)


if __name__ == "__main__":
    main()
