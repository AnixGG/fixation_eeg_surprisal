"""Refit FULL and BASE without surprisal on the original H3 folds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from lmm import cv, h3
from lmm.engine import checked_fit, profile_errors
from lmm.fit import save_fit
from protocol import preflight

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "generated"


def load_plan(main):
    digest = (HERE / "plan.sha256").read_text().split()[0]
    preflight.check_file(HERE / "plan.json", digest)
    plan = json.loads((HERE / "plan.json").read_text())
    for pair in plan["comparisons"]:
        original = pair["with"]
        reduced = pair["without"]
        names = main["models"]["specifications"][original]
        retained = [name for name in names if name != "surprisal"]
        if plan["models"][original] != names or plan["models"][reduced] != retained:
            raise ValueError(f"{reduced}: only surprisal may be removed")
    return plan


def check_design(data, names, reduced, scales):
    original = cv.design(data, names, scales)
    matrix = cv.design(data, reduced, scales)
    index = names.index("surprisal") + 1
    retained = np.delete(original, index, axis=1)
    if not np.array_equal(matrix, retained):
        raise ValueError("Retained predictors differ from H3")
    return matrix


def reference_checks(data, main, folds, plan, h3_dir):
    if len(data) != plan["expected_n"] or len(folds) != plan["participants"]:
        raise ValueError("Unexpected ablation sample")
    diagnostics = pd.read_csv(h3_dir / "cv_fit_diagnostics.csv")
    archived = pd.read_csv(h3_dir / "oof_predictions.csv", float_precision="round_trip")
    h3.check_predictions(h3_dir, data, main, folds, diagnostics, archived)

    checks = []
    columns = main["cross_validation"]["scaling"]["columns"]
    for fold in folds:
        held = fold["test_participant"]
        train, test, scales = cv.split_fold(data, fold, columns)
        for pair in plan["comparisons"]:
            name = pair["with"]
            reduced = pair["without"]
            names = plan["models"][name]
            retained = plan["models"][reduced]
            matrix = check_design(train, names, retained, scales)
            check_design(test, names, retained, scales)
            rank = np.linalg.matrix_rank(matrix)
            if rank != matrix.shape[1]:
                raise ValueError(f"{held} {reduced}: rank-deficient training design")

            with np.load(h3_dir / f"cv_{held}_{name}_fit.npz") as fit:
                predicted = cv.design(test, names, scales) @ fit["beta"]
            selected = (archived["participant_id"] == held) & (archived["model"] == name)
            saved = archived.loc[selected, "predicted"].to_numpy()
            checks.append(
                {
                    "fold": held,
                    "model": name,
                    "ablation": reduced,
                    "train_n": len(train),
                    "test_n": len(test),
                    "train_sha256": cv.id_hash(train),
                    "test_sha256": cv.id_hash(test),
                    "archive_max_abs_error": np.max(abs(saved - predicted)),
                    "reduced_rank": rank,
                    "retained_columns_equal": True,
                }
            )
    originals = [pair["with"] for pair in plan["comparisons"]]
    return archived[archived["model"].isin(originals)].copy(), pd.DataFrame(checks)


def diagnostics(held, name, fit, profile, messages):
    beta_error, loglik_error = profile_errors(fit, profile)
    return {
        "participant": held,
        "model": name,
        "n_train": int(fit.nobs),
        "loglik_ML": fit.llf,
        "variance_participant": fit.vcomp[0],
        "variance_sentence": fit.vcomp[1],
        "variance_residual": fit.scale,
        "profile_max_beta_error": beta_error,
        "profile_abs_loglik_error": loglik_error,
        "converged": fit.converged,
        "warnings": json.dumps(messages, ensure_ascii=False),
    }


def save_record(out, tag, record, attempts):
    content = json.dumps({"fit": record, "attempts": attempts}, indent=2)
    (out / f"{tag}_fit.json").write_text(content + "\n")


def save_predictions(out, tag, frame):
    frame.to_csv(out / f"{tag}_predictions.csv", index=False)


def fit_fold(data, main, fold, plan, out):
    held = fold["test_participant"]
    columns = main["cross_validation"]["scaling"]["columns"]
    train, test, scales = cv.split_fold(data, fold, columns)
    response = main["models"]["public_response"]
    settings = main["models"]["fit"]
    y = preflight.values(train, response)
    with threadpool_limits(limits=1):
        for pair in plan["comparisons"]:
            name = pair["without"]
            tag = f"cv_{held}_{name}"
            names = plan["models"][name]
            terms = [f"{term}_z" for term in names]
            formula = "EEG_response ~ " + " + ".join(terms)
            matrix = cv.design(train, names, scales)
            attempts = []
            messages = []
            try:
                fit, profile, fitted = checked_fit(
                    train, matrix, y, formula, terms, settings, attempts, messages
                )
                predicted = cv.design(test, names, scales) @ fit.fe_params.to_numpy()
                frame = cv.predictions(test, fold, name, response, predicted)
                record = diagnostics(held, name, fit, profile, messages)
                save_fit(out, tag, train, y, fit, profile, fitted)
                save_predictions(out, tag, frame)
                save_record(out, tag, record, attempts)
            except Exception as error:
                failure = {"status": "BLOCKED", "error": repr(error), "warnings": messages}
                save_record(out, tag, failure, attempts)
                raise
            print(held, name, "COMPLETED", flush=True)


def save_checks(out, checks):
    out.mkdir(parents=True, exist_ok=False)
    checks.to_csv(out / "archived_reference_checks.csv", index=False)


def run(path, h3_dir, out, jobs):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    data, main, folds = cv.load_inputs(path)
    plan = load_plan(main)
    _, checks = reference_checks(data, main, folds, plan, h3_dir)
    save_checks(out, checks)
    print(f"Verified {len(checks)} reference fits and reduced designs.", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(fit_fold, data, main, fold, plan, out) for fold in folds]
        for task in tasks:
            task.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=preflight.DEFAULT_DATA)
    parser.add_argument("--h3", type=Path, default=cv.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.data, args.h3, args.out, args.jobs)


if __name__ == "__main__":
    main()
