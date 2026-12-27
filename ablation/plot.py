"""Plot the two pooled ablation contrasts with their paired intervals."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent


def draw_panel(ax, rows, title, direction):
    colors = {"FULL": "#167465", "BASE": "#66509c"}
    ax.axvline(0, color="#5a626b", linestyle="--", linewidth=1.3)
    for name, y in [("FULL", 1), ("BASE", 0)]:
        row = rows.loc[name]
        delta = row.delta * 1e4
        low = row.CI95_low * 1e4
        high = row.CI95_high * 1e4
        ax.hlines(y, low, high, color=colors[name], linewidth=2.8)
        ax.vlines([low, high], y - 0.06, y + 0.06, color=colors[name], linewidth=1.8)
        ax.plot(delta, y, "o", color=colors[name], markersize=9)
        label = f"{delta:+.2f}"
        ax.text(delta, y + 0.17, label, ha="center", color=colors[name], weight="bold")

    ax.set_ylim(-0.4, 1.55)
    ax.margins(x=0.1)
    ax.set_yticks([1, 0], ["FULL", "BASE"])
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e9ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=20)
    ax.text(0, 1, direction, transform=ax.transAxes, fontsize=10, color="#4c5968")


def plot(table):
    pooled = table[table["aggregation"] == "pooled_OOF"]
    values = pooled.set_index(["metric", "with_surprisal"])
    if not values.index.is_unique:
        raise ValueError("Duplicate pooled comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.25, wspace=0.32)
    draw_panel(axes[0], values.loc["RMSE"], "ΔRMSE (10⁻⁴ µV)", "Lower favors surprisal")
    draw_panel(axes[1], values.loc["R2"], "ΔR² (10⁻⁴)", "Higher favors surprisal")
    fig.text(
        0.035,
        0.055,
        "With minus without surprisal   ·   Pooled predictions   ·   16 readers   ·   Paired 95% intervals",
        color="#4c5968",
    )
    return fig


def save_plot(fig, path):
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    table = pd.read_csv(args.out / "ablation_differences.csv", float_precision="round_trip")
    fig = plot(table)
    save_plot(fig, args.out / "ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
