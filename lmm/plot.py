"""Reproduce the interval plots from checked H1, H2 and H3 results."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .verify import HERE, TOLERANCE


def checked_table(folder, filename):
    table = pd.read_csv(folder / filename)
    reference = pd.read_csv(HERE / filename)
    pd.testing.assert_frame_equal(table, reference, rtol=0, atol=TOLERANCE, obj=filename)
    if not table["status"].eq("COMPLETED").all():
        raise ValueError(f"{filename} contains incomplete intervals")
    return table


def draw_intervals(ax, table, labels, xlabel):
    for pos, row in enumerate(table.itertuples()):
        ax.plot([row.CI95_low, row.CI95_high], [pos, pos], color="navy")
        ax.plot(row.estimate, pos, "o", color="navy")
    ax.set_yticks(range(len(table)), labels)
    ax.axvline(0, color="grey", ls="--")
    ax.set_xlabel(xlabel)


def h1_plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    panels = [("beta_", "Surprisal coefficient"), ("delta_", "Signed change from BASE")]
    for ax, (prefix, title) in zip(axes, panels):
        rows = table[table["estimand"].str.startswith(prefix)]
        draw_intervals(ax, rows, rows["model"], "µV per fixed surprisal SD; percentile 95% CI")
        ax.set_title(title)
    return fig


def h2_plot(table):
    fig, ax = plt.subplots(figsize=(10, 5))
    draw_intervals(ax, table, table["estimand"], "Difference of signed shifts, µV per fixed SD")
    return fig


def h3_plot(table):
    pooled = table[table["aggregation"] == "pooled_OOF"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["RMSE", "R2"]):
        rows = pooled[pooled["estimand"] == f"delta_{metric}"]
        draw_intervals(ax, rows, rows["model"], f"Delta {metric} (extended - BASE)")
    return fig


def save_plot(fig, path):
    fig.tight_layout()
    with path.open("xb") as file:
        fig.savefig(file, format="png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "generated_plots")
    args = parser.parse_args()
    h1 = checked_table(HERE / "generated_h1", "H1.csv")
    h2 = checked_table(HERE / "generated_h2", "H2.csv")
    h3 = checked_table(HERE / "generated_h3", "H3_differences.csv")
    args.out.mkdir(parents=True, exist_ok=False)
    save_plot(h1_plot(h1), args.out / "H1_intervals.png")
    save_plot(h2_plot(h2), args.out / "H2_intervals.png")
    save_plot(h3_plot(h3), args.out / "H3_intervals.png")


if __name__ == "__main__":
    main()
