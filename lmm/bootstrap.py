"""Refit the five crossed models on the saved participant draws."""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from protocol.preflight import DEFAULT_DATA, load_for_analysis, read_json

from .crossed import ClusterCache
from .engine import checked_fit
from .fit import HERE, check_inputs
from .verify import verify


def load_draws(data, settings):
    plan = read_json("bootstrap_draw_plan.json")
    readers = sorted(data["participant_id"].unique())
    if readers != plan["participants"]:
        raise ValueError("Participant order differs from the draw plan")
    if plan["seed"] != settings["seed"] or plan["bit_generator"] != settings["bit_generator"]:
        raise ValueError("Unexpected bootstrap generator or seed")

    draws = np.asarray(plan["draw_indices"])
    shape = (settings["replications"], settings["participants_per_draw"])
    rng = np.random.Generator(np.random.PCG64(plan["seed"]))
    expected = rng.integers(0, len(readers), size=shape)
    if draws.dtype.kind not in "iu" or not np.array_equal(draws, expected):
        raise ValueError("Participant draws differ from the frozen sequence")
    return draws


def prepare_models(designs, models, points):
    caches = {}
    starts = {}
    for name in models["specifications"]:
        data, matrix = designs[name]
        response = data[models["public_response"]].to_numpy(dtype=float)
        caches[name] = ClusterCache(data, matrix, response)
        with np.load(points / f"{name}_fit.npz") as fit:
            if not np.array_equal(data["observation_id"], fit["ids"]):
                raise ValueError(f"{name}: point fit uses a different row order")
            if "profile_lambda" not in fit:
                raise ValueError("Run lmm.fit again to save profile variance ratios")
            start = fit["profile_lambda"]
            if start.shape != (2,) or not np.isfinite(start).all() or (start < 0).any():
                raise ValueError(f"{name}: invalid profile variance ratios")
            starts[name] = start
    return caches, starts


def copy_readers(data, matrix, readers, draw, iteration):
    indices = []
    labels = []
    for copy, index in enumerate(draw):
        reader = readers[index]
        rows = np.flatnonzero(data["participant_id"] == reader)
        indices.extend(rows)
        label = f"b{iteration:04d}_copy{copy:02d}_{reader}"
        labels.extend([label] * len(rows))

    sample = data.iloc[indices].reset_index(drop=True)
    sample["original_participant_id"] = sample["participant_id"]
    sample["original_observation_id"] = sample["observation_id"]
    sample["participant_id"] = labels
    sample["observation_id"] = sample["participant_id"] + "|" + sample["observation_id"]
    return sample, matrix[indices]


def check_refit(name, design, cache, draw, iteration, models, terms=None):
    data, matrix = copy_readers(*design, cache.participants, draw, iteration)
    response = data[models["public_response"]].to_numpy(dtype=float)
    formula = models["formulas"][name]
    if terms is None:
        terms = [f"{term}_z" for term in models["specifications"][name]]
    settings = models["fit"]
    fit, _, _ = checked_fit(data, matrix, response, formula, terms, settings, [], [])
    cached = cache.fit(draw=draw, start=fit.vcomp / fit.scale)

    beta_error = np.max(abs(cached["beta"] - fit.fe_params.to_numpy()))
    loglik_error = abs(cached["log_likelihood"] - fit.llf)
    same_beta = beta_error <= settings["profile_fixed_beta_tolerance_uv"]
    same_loglik = loglik_error <= settings["profile_loglik_tolerance"]
    clusters = data["participant_id"].nunique()
    return {
        "model": name,
        "draw": iteration,
        "n": len(data),
        "unique_original_participants": len(set(draw)),
        "new_cluster_IDs": clusters,
        "fixed_beta_max_error": beta_error,
        "ML_loglik_abs_error": loglik_error,
        "pass": same_beta and same_loglik and clusters == len(draw),
    }


def check_engine(designs, caches, draws, models):
    checks = []
    last = len(draws) - 1
    for iteration, names in [(0, list(caches)), (last, ["BASE", "FULL"])]:
        for name in names:
            print(f"Checking {name} on draw {iteration}", flush=True)
            result = check_refit(
                name, designs[name], caches[name], draws[iteration], iteration, models
            )
            checks.append(result)
    return pd.DataFrame(checks)


def fit_draw(cache, draw, start):
    result = cache.fit(draw=draw, start=start)
    beta = result["beta"]
    ratios = result["lambda"]
    if not np.isfinite(beta).all() or not np.isfinite(ratios).all():
        raise ValueError("Non-finite bootstrap parameters")
    return {
        "status": "success",
        "participant_variance": result["participant_var"],
        "sentence_variance": result["sentence_var"],
        "residual_variance": result["sigma2"],
        "loglik": result["log_likelihood"],
        "optimizer": result["optimizer_message"],
        "boundary_variance": result["boundary_lambda"],
        "exact_zero_variance": (ratios == 0).any(),
        "beta_vector": json.dumps(beta.tolist()),
        "variance_ratios": json.dumps(ratios.tolist()),
        "gradient": json.dumps(result["gradient_normalized"].tolist()),
    }


def refit_model(name, cache, draws, start):
    records = []
    with threadpool_limits(limits=1):
        for iteration, draw in enumerate(draws):
            record = {
                "model": name,
                "iteration": iteration,
                "n": cache.n[draw].sum(),
                "unique_original_participants": len(set(draw)),
                "fresh_cluster_copies": len(draw),
            }
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    record.update(fit_draw(cache, draw, start))
                except Exception as error:
                    record.update(status="failed", reason=repr(error))
            messages = [str(warning.message) for warning in caught]
            record["warnings"] = json.dumps(messages)
            records.append(record)
            if (iteration + 1) % 500 == 0:
                print(f"{name}: {iteration + 1}/{len(draws)}", flush=True)
    return pd.DataFrame(records)


def refit_models(caches, draws, starts, jobs):
    tasks = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, cache in caches.items():
            task = pool.submit(refit_model, name, cache, draws, starts[name])
            tasks.append(task)
        tables = [task.result() for task in tasks]
    fits = pd.concat(tables, ignore_index=True)
    return fits.sort_values("iteration", kind="stable", ignore_index=True)


def save_checks(out, checks):
    checks.to_csv(out / "bootstrap_engine_validation.csv", index=False)


def save_fits(out, fits):
    fits.to_csv(out / "bootstrap_fits.csv", index=False)


def run(data, points, out, jobs):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    designs = load_for_analysis(data)
    plan = read_json("plan.json")
    models = plan["models"]
    check_inputs(designs, models)
    verify(points)
    settings = plan["inference"]["resampling_configuration"]
    draws = load_draws(designs["BASE"][0], settings)
    caches, starts = prepare_models(designs, models, points)

    out.mkdir(parents=True, exist_ok=False)
    checks = check_engine(designs, caches, draws, models)
    save_checks(out, checks)
    if not checks["pass"].all():
        raise RuntimeError("Cached ML disagrees with explicit cluster copies")

    fits = refit_models(caches, draws, starts, jobs)
    save_fits(out, fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--points", type=Path, default=HERE / "generated")
    parser.add_argument("--out", type=Path, default=HERE / "generated_h1")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.points, args.out, args.jobs)


if __name__ == "__main__":
    main()
