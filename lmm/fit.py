"""Fit the five main models on the same first fixations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from protocol.preflight import DEFAULT_DATA, load_for_analysis, read_json

from .engine import checked_fit, profile_errors

HERE = Path(__file__).resolve().parent


def check_inputs(designs, models):
    base, _ = designs["BASE"]
    keys = ["observation_id", "participant_id", "sentence_id", models["public_response"]]
    expected = base[keys]
    for name in models["specifications"]:
        data, _ = designs[name]
        if not data[keys].equals(expected):
            raise ValueError(f"{name}: rows, groups or response differ from BASE")


def diagnostics(name, data, fit, profile, messages):
    sorted_ids = sorted(data["observation_id"])
    encoded_ids = "\n".join(sorted_ids).encode()
    beta_error, loglik_error = profile_errors(fit, profile)
    ratios = fit.vcomp / fit.scale
    return {
        "model": name,
        "status": "COMPLETED",
        "n": len(data),
        "participants": data["participant_id"].nunique(),
        "sentences": data["sentence_id"].nunique(),
        "IDs_sha256": hashlib.sha256(encoded_ids).hexdigest(),
        "ML": not fit.reml,
        "converged": fit.converged,
        "loglik": fit.llf,
        "AIC": fit.aic,
        "BIC": fit.bic,
        "participant_variance_uv2": fit.vcomp[0],
        "sentence_variance_uv2": fit.vcomp[1],
        "residual_variance_uv2": fit.scale,
        "exact_zero_variance": (fit.vcomp == 0).any(),
        "near_boundary_ratio": (ratios < 1e-8).any(),
        "profile_beta_max_error": beta_error,
        "profile_loglik_error": loglik_error,
        "warnings": json.dumps(messages, ensure_ascii=False),
        "formula": fit.model.formula,
    }


def coefficients(name, fit):
    estimates = fit.fe_params
    errors = fit.bse_fe
    if not np.isfinite(estimates).all() or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError(f"{name}: invalid coefficient or standard error")
    return pd.DataFrame(
        {
            "model": name,
            "estimand": estimates.index,
            "estimate": estimates.to_numpy(),
            "SE": errors.to_numpy(),
        }
    )


def save_fit(out, name, data, response, fit, profile, fitted):
    columns = fit.fe_params.index
    covariance = fit.cov_params().loc[columns, columns]
    np.savez_compressed(
        out / f"{name}_fit.npz",
        ids=data["observation_id"].to_numpy(dtype=str),
        beta=fit.fe_params.to_numpy(),
        SE=fit.bse_fe.to_numpy(),
        covariance=covariance.to_numpy(),
        vc=fit.vcomp,
        residual_variance=fit.scale,
        profile_beta=profile["beta"],
        profile_lambda=profile["lambda"],
        profile_gradient=profile["gradient_normalized"],
        fitted=fitted,
        residuals=response - fitted,
    )


def save_tables(out, estimates, checks, attempts):
    if estimates:
        combined = pd.concat(estimates, ignore_index=True)
        combined.to_csv(out / "coefficients.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "model_diagnostics.csv", index=False)
    content = json.dumps(attempts, ensure_ascii=False, indent=2)
    (out / "attempts.json").write_text(content + "\n")


def fit_models(designs, models, columns, out):
    estimates = []
    checks = []
    attempts = {}
    failed = []
    for name, terms in columns.items():
        data, matrix = designs[name]
        matrix = np.ascontiguousarray(matrix)
        response = data[models["public_response"]].to_numpy(dtype=float)
        formula = models["formulas"][name]
        attempts[name] = []
        messages = []
        print(f"Fitting {name}", flush=True)
        try:
            fit, profile, fitted = checked_fit(
                data, matrix, response, formula, terms, models["fit"], attempts[name], messages
            )
            table = coefficients(name, fit)
            record = diagnostics(name, data, fit, profile, messages)
            save_fit(out, name, data, response, fit, profile, fitted)
        except Exception as error:
            failed.append(name)
            checks.append(
                {
                    "model": name,
                    "status": "BLOCKED",
                    "error": repr(error),
                    "warnings": json.dumps(messages, ensure_ascii=False),
                }
            )
            print(f"{name} blocked: {error}", flush=True)
            continue
        estimates.append(table)
        checks.append(record)

    save_tables(out, estimates, checks, attempts)
    if failed:
        raise RuntimeError(f"See {out}/model_diagnostics.csv for blocked models: {failed}")


def run(path, out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    designs = load_for_analysis(path)
    models = read_json("plan.json")["models"]
    check_inputs(designs, models)
    out.mkdir(parents=True, exist_ok=False)
    columns = {}
    for name, predictors in models["specifications"].items():
        columns[name] = [f"{term}_z" for term in predictors]
    fit_models(designs, models, columns, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.out)


if __name__ == "__main__":
    main()
