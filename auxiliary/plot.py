"""Plot the conditional residual diagnostics for BASE and FULL."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MODELS = ["BASE", "FULL"]


def diagnostics(name, fit):
    fig, (qq, scatter) = plt.subplots(1, 2, figsize=(10, 4))
    residuals = fit["residuals"]
    stats.probplot(residuals, dist="norm", plot=qq)
    qq.set_title(f"{name}: conditional residual QQ")
    scatter.hexbin(fit["fitted"], residuals, gridsize=55, mincnt=1, cmap="viridis")
    scatter.set_xlabel("Conditional fitted EEG, µV")
    scatter.set_ylabel("Residual, µV")
    scatter.axhline(0, color="r", lw=0.8)
    return fig


def lag_plot(records):
    fig, ax = plt.subplots(figsize=(9, 4))
    for pos, name in enumerate(MODELS):
        subset = records[records["model"] == name]
        lag = subset["lag1_conditional_residual_correlation"]
        ax.scatter(np.repeat(pos, len(subset)), lag, s=10, alpha=0.4, label=name)
    ax.set_xticks([0, 1], MODELS)
    ax.set_ylabel("Lag-1 conditional residual correlation by participant/run")
    ax.axhline(0, color="k", lw=0.6)
    return fig


def save_plot(fig, path):
    fig.tight_layout()
    with path.open("xb") as file:
        fig.savefig(file, format="png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, default=HERE.parent / "lmm" / "generated")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    records = pd.read_csv(args.out / "residual_serial_dependence.csv", float_precision="round_trip")
    for name in MODELS:
        with np.load(args.points / f"{name}_fit.npz") as fit:
            fig = diagnostics(name, fit)
        save_plot(fig, args.out / f"diagnostics_{name}.png")
    save_plot(lag_plot(records), args.out / "residual_lag1.png")


if __name__ == "__main__":
    main()
