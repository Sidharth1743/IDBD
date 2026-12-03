"""Step-size trajectory and fixed-rate error for one Experiment 2 setting."""

import csv
import pathlib
import sys

import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RELEVANT_COLOR = "#E76F51"
IRRELEVANT_COLOR = "#264653"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 13,
    "legend.fontsize": 12,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "lines.linewidth": 1.8,
})


def read_columns(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return rows


def figure_4(name):
    rows = read_columns(HERE / f"alphas_{name}.csv")
    steps = [float(row["step"]) / 1000.0 for row in rows]
    relevant = [float(row["relevant"]) for row in rows]
    irrelevant = [float(row["irrelevant"]) for row in rows]

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(steps, relevant, color=RELEVANT_COLOR, label="Relevant")
    ax.plot(steps, irrelevant, color=IRRELEVANT_COLOR, label="Irrelevant")
    ax.set_xlabel("Time steps (thousands of examples)")
    ax.set_ylabel(r"Learning rate ($\alpha$)")
    ax.legend(loc="lower right")
    fig.savefig(HERE / f"optimal_{name}_alpha.png")


def figure_5(name):
    rows = read_columns(HERE / f"results_fixed_{name}.csv")
    alpha = [float(row["alpha"]) for row in rows]
    mse = [float(row["mse"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(alpha, mse, color=RELEVANT_COLOR)
    ax.set_xlabel(r"$\alpha$ of relevant inputs")
    ax.set_ylabel("Asymptotic Error")
    fig.savefig(HERE / f"optimal_{name}_fixed.png")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("paper", "scaled"):
        sys.exit("usage: plot_exp_optimal.py paper|scaled")
    figure_4(sys.argv[1])
    figure_5(sys.argv[1])
