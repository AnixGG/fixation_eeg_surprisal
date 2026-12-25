"""Fit the five v2.1 models with one reader held out at a time."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from protocol import preflight

from .engine import checked_fit, profile_errors
from .fit import HERE, save_fit

DEFAULT_OUT = HERE / "generated_h3"


def id_hash(rows):
    ids = sorted(rows["observation_id"])
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def training_scales(train, columns):
    scales = {}
    transforms = preflight.read_json("main_scales.json")
    for name in columns:
        values = preflight.values(train, name)
        transform = transforms[name]["transform"]
        if transform == "log1p":
            if (values < 0).any():
                raise ValueError(f"Negative {name}")
            values = np.log1p(values)
        sd = float(values.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Invalid training SD for {name}")
        scales[name] = {
            "mean": float(values.mean()),
            "sd": sd,
            "ddof": 0,
            "transform": transform,
        }
    return scales


def split_fold(data, fold, columns):
    held = fold["test_participant"]
    is_test = data["participant_id"] == held
    train = data[~is_test]
    test = data[is_test]
    readers = sorted(train["participant_id"].unique())
    if readers != fold["train_participants"] or len(readers) != 15 or held in readers:
        raise ValueError(f"{held}: wrong training readers")
    if len(train) != fold["train_n"] or len(test) != fold["test_n"]:
        raise ValueError(f"{held}: wrong fold size")
    if train["observation_id"].isin(test["observation_id"]).any():
        raise ValueError(f"{held}: overlapping train and test IDs")
    if id_hash(train) != fold["train_observation_ids_sha256"]:
        raise ValueError(f"{held}: wrong training observations")
    if id_hash(test) != fold["test_observation_ids_sha256"]:
        raise ValueError(f"{held}: wrong test observations")
    scales = training_scales(train, columns)
    if scales != fold["scales"]:
        raise ValueError(f"{held}: training scales differ from the frozen fold")
    return train, test, scales


def load_inputs(path):
    designs = preflight.load_for_analysis(path)
    data = designs["BASE"][0]
    plan = preflight.read_json("plan.json")
    cv = plan["cross_validation"]
    folds = preflight.read_json("cv_plan.json")["folds"]
    roles = pd.read_csv(preflight.HERE / "cv_participant_folds.csv")
    readers = sorted(data["participant_id"].unique())
    held = [fold["test_participant"] for fold in folds]
    if held != readers or len(folds) != cv["fold_configuration"]["folds"]:
        raise ValueError("Expected one fold per participant in sorted order")
    if list(plan["models"]["specifications"]) != cv["model_comparison"]:
        raise ValueError("Unexpected CV model order")
    if len(roles) != len(readers) * len(folds):
        raise ValueError("Wrong number of participant roles")
    for fold in folds:
        group = roles[roles["fold"] == fold["fold"]]
        training = group.loc[group["role"] == "train", "participant_id"]
        test = group.loc[group["role"] == "test", "participant_id"]
        if training.tolist() != fold["train_participants"] or test.tolist() != [
            fold["test_participant"]
        ]:
            raise ValueError(f"Wrong participant roles for {fold['fold']}")
    return data, plan, folds


def design(data, names, scales):
    predictors = preflight.scale_predictors(data, scales, names)
    predictors.insert(0, "intercept", 1.0)
    return np.ascontiguousarray(predictors.to_numpy())


def predictions(test, fold, name, response, predicted):
    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite fixed-effect predictions")
    return pd.DataFrame(
        {
            "fold": fold["fold"],
            "model": name,
            "observation_id": test["observation_id"],
            "participant_id": test["participant_id"],
            "sentence_id": test["sentence_id"],
            "observed": test[response],
            "predicted": predicted,
        }
    )


def diagnostics(fold, name, fit, profile, messages, main_sd):
    beta_error, loglik_error = profile_errors(fit, profile)
    beta = fit.fe_params["surprisal_z"]
    se = fit.bse_fe["surprisal_z"]
    train_sd = fold["scales"]["surprisal"]["sd"]
    return {
        "heldout_participant": fold["test_participant"],
        "model": name,
        "status": "COMPLETED",
        "train_n": fold["train_n"],
        "test_n": fold["test_n"],
        "train_participants": len(fold["train_participants"]),
        "train_IDs_sha256": fold["train_observation_ids_sha256"],
        "test_IDs_sha256": fold["test_observation_ids_sha256"],
        "training_only_scaling": True,
        "all_random_effects_zero_at_prediction": True,
        "beta_surprisal_uv_per_train_SD": beta,
        "beta_surprisal_uv_per_main_SD": beta * main_sd / train_sd,
        "SE_surprisal_uv_per_main_SD": se * main_sd / train_sd,
        "loglik_ML": fit.llf,
        "participant_variance_uv2": fit.vcomp[0],
        "sentence_variance_uv2": fit.vcomp[1],
        "residual_variance_uv2": fit.scale,
        "converged": fit.converged,
        "warnings": json.dumps(messages),
        "profile_max_beta_error": beta_error,
        "profile_loglik_error": loglik_error,
        "train_scaling": json.dumps(fold["scales"], sort_keys=True),
    }


def save_fold(out, held, records, frames, attempts):
    pd.DataFrame(records).to_csv(out / f"cv_{held}_summary.csv", index=False)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out / f"cv_{held}_predictions.csv", index=False)
    content = json.dumps(attempts, indent=2)
    (out / f"cv_{held}_attempts.json").write_text(content + "\n")


def fit_fold(data, plan, fold, out):
    models = plan["models"]
    cv = plan["cross_validation"]
    held = fold["test_participant"]
    main_sd = cv["coefficient_reporting"]["main_SD_bits"]
    train, test, scales = split_fold(data, fold, cv["scaling"]["columns"])
    response = models["public_response"]
    y = preflight.values(train, response)
    records = []
    frames = []
    attempts = {}
    with threadpool_limits(limits=1):
        for name, names in models["specifications"].items():
            terms = [f"{term}_z" for term in names]
            formula = models["formulas"][name]
            messages = []
            attempts[name] = []
            try:
                matrix = design(train, names, scales)
                fit, profile, fitted = checked_fit(
                    train, matrix, y, formula, terms, models["fit"], attempts[name], messages
                )
                test_matrix = design(test, names, scales)
                predicted = test_matrix @ fit.fe_params.to_numpy()
                frame = predictions(test, fold, name, response, predicted)
                record = diagnostics(fold, name, fit, profile, messages, main_sd)
                save_fit(out, f"cv_{held}_{name}", train, y, fit, profile, fitted)
                frames.append(frame)
            except Exception as error:
                record = {
                    "heldout_participant": held,
                    "model": name,
                    "status": "BLOCKED",
                    "error": repr(error),
                    "warnings": json.dumps(messages),
                }
            records.append(record)
            print(held, name, record["status"], record.get("error", ""), flush=True)
    save_fold(out, held, records, frames, attempts)


def save_combined(out, folds):
    checks = []
    frames = []
    for fold in folds:
        held = fold["test_participant"]
        checks.append(pd.read_csv(out / f"cv_{held}_summary.csv"))
        path = out / f"cv_{held}_predictions.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    diagnostics = pd.concat(checks, ignore_index=True)
    diagnostics.to_csv(out / "cv_fit_diagnostics.csv", index=False)
    if frames:
        predictions = pd.concat(frames, ignore_index=True)
        predictions.to_csv(out / "oof_predictions.csv", index=False)
    if not diagnostics["status"].eq("COMPLETED").all():
        raise RuntimeError(f"Blocked fits in {out}/cv_fit_diagnostics.csv")


def run(path, out, jobs):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    data, plan, folds = load_inputs(path)
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(fit_fold, data, plan, fold, out) for fold in folds]
        for task in tasks:
            task.result()
    save_combined(out, folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=preflight.DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.data, args.out, args.jobs)


if __name__ == "__main__":
    main()
