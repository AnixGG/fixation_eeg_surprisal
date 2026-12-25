"""Compare a fresh run with the five archived v2.1 point fits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-8


def compare_table(out, name):
    expected = pd.read_csv(HERE / name, float_precision="round_trip")
    actual = pd.read_csv(out / name, float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=TOLERANCE)
    return actual


def check_fit(path, info, coefficients):
    with np.load(path, allow_pickle=False) as fit:
        ids = fit["ids"]
        if len(ids) != info.n or len(set(ids)) != info.n:
            raise ValueError(f"{info.model}: missing or duplicate observations")
        encoded = "\n".join(sorted(ids)).encode()
        if hashlib.sha256(encoded).hexdigest() != info.IDs_sha256:
            raise ValueError(f"{info.model}: observation IDs changed")

        expected = {
            "beta": coefficients["estimate"].to_numpy(),
            "SE": coefficients["SE"].to_numpy(),
            "vc": [info.participant_variance_uv2, info.sentence_variance_uv2],
            "residual_variance": info.residual_variance_uv2,
        }
        for key, values in expected.items():
            label = f"{info.model}: {key}"
            np.testing.assert_allclose(fit[key], values, atol=TOLERANCE, rtol=0, err_msg=label)
    return ids


def verify(out):
    coefficients = compare_table(out, "coefficients.csv")
    diagnostics = compare_table(out, "model_diagnostics.csv")
    base_ids = None
    for info in diagnostics.itertuples():
        terms = coefficients[coefficients["model"] == info.model]
        path = out / f"{info.model}_fit.npz"
        ids = check_fit(path, info, terms)
        if base_ids is None:
            base_ids = ids
        elif not np.array_equal(ids, base_ids):
            raise ValueError(f"{info.model}: observation order differs from BASE")
    print(f"Verified {len(diagnostics)} models and {len(coefficients)} fixed coefficients.")
    return coefficients, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    verify(args.out)


if __name__ == "__main__":
    main()
