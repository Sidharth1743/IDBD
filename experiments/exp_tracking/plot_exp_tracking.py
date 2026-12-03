"""Asymptotic error of LMS and IDBD for one experiment setting."""

import csv
import pathlib
import sys

import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUR_COLOR = "#E76F51"
BASELINE_COLOR = "#264653"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "lines.linewidth": 1.8,
})


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("paper", "scaled"):
        sys.exit("usage: plot_exp_tracking.py paper|scaled")
    name = sys.argv[1]

    lms_x, lms_y = [], []
    idbd_x, idbd_y = [], []
    with (HERE / f"results_{name}.csv").open() as handle:
        for row in csv.DictReader(handle):
            parameter = float(row["parameter"])
            mse = float(row["mse"])
            if row["algorithm"] == "LMS":
                lms_x.append(parameter)
                lms_y.append(mse)
            else:
                idbd_x.append(parameter)
                idbd_y.append(mse)

    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    ax.plot(idbd_x, idbd_y, color=OUR_COLOR, label=r"IDBD ($\theta$)")
    ax.set_xlim(0.0, max(idbd_x))
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("Asymptotic Error")

    top = ax.twiny()
    top.plot(lms_x, lms_y, color=BASELINE_COLOR, label=r"LMS ($\alpha$)")
    top.set_xlim(0.0, max(lms_x))
    top.set_xlabel(r"$\alpha$")

    handles, labels = ax.get_legend_handles_labels()
    handles_top, labels_top = top.get_legend_handles_labels()
    ax.legend(handles + handles_top, labels + labels_top, loc="upper right")
    fig.savefig(HERE / f"tracking_{name}.png")


if __name__ == "__main__":
    main()
