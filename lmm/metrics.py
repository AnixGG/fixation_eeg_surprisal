"""Score held-out predictions and resample whole readers."""

import numpy as np
import pandas as pd

POOLED = "pooled_OOF"
MACRO = "equal_participant_macro"


def scores(observed, predicted):
    if len(observed) == 0 or observed.shape != predicted.shape:
        raise ValueError("Missing or unequal observed and predicted EEG")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite observed or predicted EEG")
    tss = np.sum((observed - observed.mean()) ** 2)
    if tss <= 0:
        raise ValueError("R2 is undefined for constant observed EEG")
    sse = np.sum((observed - predicted) ** 2)
    return {"RMSE": np.sqrt(sse / len(observed)), "R2": 1 - sse / tss, "n": len(observed)}


def reader_scores(frame, readers):
    groups = []
    metrics = []
    totals = []
    for reader in readers:
        rows = frame[frame["participant_id"] == reader]
        observed = rows["observed"].to_numpy(dtype=float)
        predicted = rows["predicted"].to_numpy(dtype=float)
        result = scores(observed, predicted)
        groups.append((observed, predicted))
        metrics.append({"participant_id": reader, **result})
        totals.append(
            {
                "sum": observed.sum(),
                "squares": observed @ observed,
                "sse": np.sum((observed - predicted) ** 2),
            }
        )
    return groups, pd.DataFrame(metrics), pd.DataFrame(totals)


def aggregate(groups, metrics, indices):
    observed = np.concatenate([groups[i][0] for i in indices])
    predicted = np.concatenate([groups[i][1] for i in indices])
    selected = metrics.iloc[indices]
    macro = {}
    for key in ["RMSE", "R2"]:
        macro[key] = selected[key].to_numpy().mean()
    return {POOLED: scores(observed, predicted), MACRO: macro}


def resample(metrics, totals, draws):
    weights = np.stack([np.bincount(draw, minlength=len(metrics)) for draw in draws])
    n = weights @ metrics["n"].to_numpy()
    observed_sum = weights @ totals["sum"].to_numpy()
    tss = weights @ totals["squares"].to_numpy() - observed_sum * observed_sum / n
    if (tss <= 0).any():
        raise ValueError("R2 is undefined in a bootstrap draw")
    sse = weights @ totals["sse"].to_numpy()
    pooled = {"RMSE": np.sqrt(sse / n), "R2": 1 - sse / tss}
    macro = {}
    for key in ["RMSE", "R2"]:
        macro[key] = weights @ metrics[key].to_numpy() / len(metrics)
    return {POOLED: pooled, MACRO: macro}


def evaluate(name, frame, readers, draws):
    groups, metrics, totals = reader_scores(frame, readers)
    points = aggregate(groups, metrics, np.arange(len(readers)))
    bootstrap = resample(metrics, totals, draws)
    checks = []
    for index in [0, 1, len(draws) - 1]:
        direct = aggregate(groups, metrics, draws[index])
        errors = []
        for method in [POOLED, MACRO]:
            for key in ["RMSE", "R2"]:
                estimate = bootstrap[method][key][index]
                errors.append(abs(estimate - direct[method][key]))
        error = max(errors)
        if not error < 1e-10:
            raise ValueError(f"{name}: bootstrap scores differ on draw {index}")
        checks.append({"model": name, "draw": index, "max_abs_error": error, "pass": True})
    metrics.insert(0, "model", name)
    return points, metrics, bootstrap, checks
