"""Crossed Gaussian ML with a second, profiled likelihood calculation."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import linalg
from statsmodels.regression.mixed_linear_model import MixedLMParams
from threadpoolctl import threadpool_limits

from .crossed import ClusterCache


def build_model(data, matrix, response, formula, terms):
    frame = pd.DataFrame(
        {
            "EEG_response": response,
            "participant_id": data["participant_id"].to_numpy(dtype=str).astype(object),
            "sentence_id": data["sentence_id"].to_numpy(dtype=str).astype(object),
        }
    )
    for index, term in enumerate(terms, start=1):
        frame[term] = matrix[:, index]

    intercepts = {"participant": "0+C(participant_id)", "sentence": "0+C(sentence_id)"}
    model = smf.mixedlm(
        formula,
        frame,
        groups=np.zeros(len(frame)),
        re_formula="0",
        vc_formula=intercepts,
        use_sparse=True,
    )
    if model.exog_names != ["Intercept", *terms]:
        raise ValueError("Unexpected fixed-effect terms")
    if not np.allclose(model.exog, matrix, atol=1e-12, rtol=1e-12):
        raise ValueError("Patsy changed the fixed design")
    if model.k_re != 0 or model.k_vc != 2 or len(model.group_labels) != 1:
        raise ValueError("Expected two crossed random intercepts")
    if model.exog_vc.names != ["participant", "sentence"]:
        raise ValueError("Unexpected variance component order")

    readers, sentences = model.exog_vc.mats
    if readers[0].shape[1] != frame["participant_id"].nunique():
        raise ValueError("Unexpected reader intercept count")
    if sentences[0].shape[1] != frame["sentence_id"].nunique():
        raise ValueError("Sentence intercepts must be shared across readers")
    return model


def try_fit(model, method, maxiter, attempts, messages, start=None):
    phase = "initial" if start is None else "profile_refined"
    candidate = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            candidate = model.fit(
                start_params=start, reml=False, method=method, maxiter=maxiter, disp=False
            )
            attempts.append(
                {
                    "phase": phase,
                    "method": method,
                    "converged": bool(candidate.converged),
                    "loglik": float(candidate.llf),
                }
            )
        except Exception as error:
            messages.append(f"{phase} {method}: {error!r}")
            candidate = None
        for warning in caught:
            messages.append(f"{phase} {method}: {warning.message}")
    if candidate is None or not candidate.converged:
        return None
    return candidate


def profile_errors(fit, profile):
    difference = np.asarray(fit.fe_params) - profile["beta"]
    beta_error = float(np.max(abs(difference)))
    loglik_error = float(abs(fit.llf - profile["log_likelihood"]))
    return beta_error, loglik_error


def estimate(model, cache, settings, attempts, messages):
    methods = settings["optimizers"]
    maxiter = settings["maxiter"]
    for method in methods:
        initial = try_fit(model, method, maxiter, attempts, messages)
        if initial is not None:
            break
    else:
        raise RuntimeError("Initial ML fit did not converge")

    ratios = initial.vcomp / initial.scale
    profile = cache.fit(start=ratios)
    start = MixedLMParams.from_components(
        fe_params=profile["beta"],
        cov_re=np.zeros((0, 0)),
        vcomp=np.maximum(profile["lambda"], 1e-8),
    )

    best = initial
    for method in methods:
        refined = try_fit(model, method, maxiter, attempts, messages, start)
        if refined is not None and refined.llf > best.llf:
            best = refined

        beta_error, loglik_error = profile_errors(best, profile)
        same_beta = beta_error <= settings["profile_fixed_beta_tolerance_uv"]
        same_loglik = loglik_error <= settings["profile_loglik_tolerance"]
        if same_beta and same_loglik:
            return best, profile
    raise RuntimeError(f"Profile disagreement (beta {beta_error}, loglik {loglik_error})")


def conditional_fitted(data, matrix, response, fit):
    readers, reader_idx = np.unique(data["participant_id"].astype(str), return_inverse=True)
    sentences, sentence_idx = np.unique(data["sentence_id"].astype(str), return_inverse=True)
    counts = np.zeros((len(readers), len(sentences)))
    np.add.at(counts, (reader_idx, sentence_idx), 1)
    reader_counts = counts.sum(axis=1)
    sentence_counts = counts.sum(axis=0)

    fixed = matrix @ np.asarray(fit.fe_params)
    residual = response - fixed
    reader_sums = np.bincount(reader_idx, weights=residual)
    sentence_sums = np.bincount(sentence_idx, weights=residual)

    reader_ratio, sentence_ratio = fit.vcomp / fit.scale
    shrinkage = 1 / (1 + sentence_ratio * sentence_counts)
    weights = sentence_ratio * shrinkage
    weighted_counts = counts * weights
    reader_info = np.diag(reader_counts) - weighted_counts @ counts.T
    system = np.eye(len(readers)) + reader_ratio * reader_info
    adjusted = reader_sums - weighted_counts @ sentence_sums

    reader_score = linalg.solve(system, adjusted, assume_a="pos")
    correction = reader_ratio * counts.T @ reader_score
    sentence_score = shrinkage * (sentence_sums - correction)
    reader_effects = reader_ratio * reader_score[reader_idx]
    sentence_effects = sentence_ratio * sentence_score[sentence_idx]
    return fixed + reader_effects + sentence_effects


def checked_fit(data, matrix, response, formula, terms, settings, attempts, messages):
    model = build_model(data, matrix, response, formula, terms)
    cache = ClusterCache(data, matrix, response)
    with threadpool_limits(limits=1):
        best, profile = estimate(model, cache, settings, attempts, messages)

    fitted = conditional_fitted(data, matrix, response, best)
    try:
        reference = best.fittedvalues.to_numpy()
    except ValueError:
        messages.append(
            "statsmodels BLUP unavailable at singular covariance; analytic equivalent used"
        )
    else:
        difference = np.max(abs(reference - fitted))
        if not difference < 1e-5:
            raise RuntimeError("Conditional fitted values disagree")

    return best, profile, fitted
