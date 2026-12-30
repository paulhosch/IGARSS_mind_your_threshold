"""Draw Figs. 1 and 2 and write Table I of the paper. Run analysis.py first.

Writes figures/fig1.pdf, figures/fig2.pdf and figures/table1.tex. Needs a LaTeX installation for the text in the figures.
Usage: python figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from analysis import Run

ROOT = Path(__file__).resolve().parent
RESULTS, OUT = ROOT / "results", ROOT / "figures"
PAGE_WIDTH, COLUMN_WIDTH = 7.16, 3.49  # inches

BLUE, ORANGE, GREEN, PURPLE = "#0173b2", "#de8f05", "#029e73", "#cc78bc"
MODELS = {"unet": "U-Net", "floodvit": "FloodViT", "rf": "Random forest"}

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": .6, "axes.labelpad": 2,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.borderaxespad": 0})


def fig1():
    """One tile mapped by the same U-Net (seed 0) with the threshold tuned on F1 at 5 % and at 43 % prevalence."""
    tile = np.load(ROOT / "data" / "fig1_tile" / "tile.npz")
    label, score_bin = tile["label"], tile["score_bin"]  # label: 0 dry, 1 permanent water, 2 flood
    run = Run("unet", "prev08")
    flood_id = run.floods.index(str(tile["flood"]))

    color = {"dry": "#f4f4f4", "found": "#56b4e9", "missed": "#262626", "false": "#d55e00", "permanent": "#c6c6c6"}
    names = {"found": "flood (found)", "missed": "flood missed", "false": "false alarm", "permanent": "permanent water"}

    def paint(mapped):
        image = np.empty((*label.shape, 3))
        image[:] = to_rgb(color["dry"])
        image[(label == 2) & mapped] = to_rgb(color["found"])
        image[(label == 2) & ~mapped] = to_rgb(color["missed"])
        image[(label == 0) & mapped] = to_rgb(color["false"])
        image[label == 1] = to_rgb(color["permanent"])
        return image

    size, height = 1.73, 2.4
    gap = (PAGE_WIDTH - 4 * size) / 3
    fig = plt.figure(figsize=(PAGE_WIDTH, height))
    axes = [fig.add_axes([i * (size + gap) / PAGE_WIDTH, .44 / height, size / PAGE_WIDTH, size / height]) for i in range(4)]
    axes[0].imshow(tile["vv"], cmap="gray", vmin=60, vmax=220, interpolation="nearest")
    axes[1].imshow(paint(label == 2), interpolation="nearest")
    titles = ("Sentinel-1 image (VV)", "Reference", r"Tuned at 5\,\% prevalence", r"Tuned at 43\,\% prevalence")
    for ax, title in zip(axes, titles):
        ax.set_title(title, pad=3)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set(color="#a0a0a0", lw=.4)
    for ax, prevalence in zip(axes[2:], (.05, .43)):
        threshold = run.tuned_bins(run.curve("F1", prevalence), np.ones(run.n))[0][flood_id]
        mapped = score_bin >= threshold
        recall, specificity = mapped[label == 2].mean(), 1 - mapped[label == 0].mean()
        ax.imshow(paint(mapped), interpolation="nearest")
        ax.set_xlabel(f"recall {recall:.2f}, specificity {specificity:.2f}", labelpad=3)
    fig.legend(handles=[Patch(fc=color[k], label=n) for k, n in names.items()], loc="lower center",
               bbox_to_anchor=(.5, .012), ncols=4, handlelength=1.1, handleheight=.75, handletextpad=.5, columnspacing=2)
    fig.savefig(OUT / "fig1.pdf")


def fig2():
    """Selected threshold, recall and specificity of the U-Net against training and validation prevalence."""
    points = pd.read_csv(RESULTS / "operating_points.csv", dtype={"rule": str})
    columns = [("training", "training_prevalence", "(a) Training", r"Training prevalence (\%)",
                [("0.5", ORANGE, "s", "--", "threshold 0.5"), ("F1", GREEN, "^", "-", "re-tuned on F1")]),
               ("validation", "validation_prevalence", "(b) Validation", r"Validation prevalence (\%)",
                [("F1", BLUE, "o", "-", "tuned on F1"), ("J", PURPLE, "D", "--", "tuned on $J$")])]
    fig, axes = plt.subplots(3, 2, figsize=(COLUMN_WIDTH, 4.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=.18, right=.985, top=.955, bottom=.165, wspace=.09, hspace=.16)
    for col, (varied, x, title, xlabel, lines) in enumerate(columns):
        for rule, color, marker, style, label in lines:
            d = points[(points.varied == varied) & (points.rule == rule)].sort_values(x)
            for row, outcome in enumerate(("threshold", "recall", "specificity")):
                axes[row, col].plot(d[x], d[outcome], color=color, marker=marker, ms=4.5, lw=1.2, ls=style, label=label)
        axes[0, col].set_title(title, pad=4)
        axes[2, col].set_xlabel(xlabel)
        axes[2, col].legend(loc="upper center", bbox_to_anchor=(.5, -.33), handlelength=2.4, labelspacing=.2)
    for ax in axes.flat:
        ax.grid(color="#e4e4e4", lw=.5)
        ax.set_axisbelow(True)
    axes[0, 0].set(ylabel="Threshold", ylim=(0, .75), yticks=[0, .2, .4, .6], xlim=(0, 46), xticks=[0, 10, 20, 30, 40])
    axes[1, 0].set(ylabel="Recall", ylim=(.65, .96), yticks=[.7, .8, .9])
    axes[2, 0].set(ylabel="Specificity", ylim=(.91, 1), yticks=[.92, .94, .96, .98, 1])
    fig.align_ylabels(axes[:, 0])
    fig.savefig(OUT / "fig2.pdf")


def table1():
    """Rows of Table I: changes in recall and specificity with 95 % intervals."""
    changes = pd.read_csv(RESULTS / "changes.csv").query("used_in == 'Table I'")
    titles = {"training prevalence 8.4 to 30.2 %, threshold 0.5": "Training prevalence, threshold 0.5",
              "training prevalence 8.4 to 30.2 %, re-tuned": "Training prevalence, re-tuned",
              "validation prevalence 8.4 to 30.2 %, F1": "Validation prevalence, F1",
              "tuning metric F1 to J at 10 %": "Tuning metric, F1 to $J$"}

    def number(v, sign=""):
        text = f"{v:{sign}.3f}"
        return "$0.000$" if float(text) == 0 else f"${text}$"

    changes = changes.set_index(["comparison", "model", "outcome"])
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r" & Recall & Specificity \\", r"\midrule"]
    for comparison, title in titles.items():
        lines.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for model, name in MODELS.items():
            cells = [name]
            for outcome in ("recall", "specificity"):
                r = changes.loc[(comparison, model, outcome)]
                cells.append(f"{number(r.change, '+')} [{number(r.lower)}, {number(r.upper)}]")
            lines.append(r"\enspace " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table1.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig1()
    fig2()
    table1()
    print(f"written to {OUT}")
