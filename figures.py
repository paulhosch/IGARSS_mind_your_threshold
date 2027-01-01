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
PAGE_WIDTH = 7.16  # inches

BLUE, ORANGE, GREEN, PURPLE = "#0173b2", "#de8f05", "#029e73", "#cc78bc"
MODELS = {"unet": "U-Net", "floodvit": "FloodViT", "rf": "Random forest"}

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.linewidth": .6, "axes.labelpad": 2,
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
        ax.spines[:].set_visible(False)
    tile_prevalence = (label == 2).sum() / (label != 1).sum()  # permanent water is excluded
    axes[1].set_xlabel(rf"prevalence {100 * tile_prevalence:.0f}\,\%", labelpad=3)
    for ax, prevalence in zip(axes[2:], (.05, .43)):
        threshold = run.tuned_bins(run.curve("F1", prevalence), np.ones(run.n))[0][flood_id]
        mapped = score_bin >= threshold
        recall, specificity = mapped[label == 2].mean(), 1 - mapped[label == 0].mean()
        ax.imshow(paint(mapped), interpolation="nearest")
        ax.set_xlabel(f"recall {recall:.2f}, specificity {specificity:.2f}", labelpad=3)
    fig.legend(handles=[Patch(fc=color[k], label=n) for k, n in names.items()], loc="lower center",
               bbox_to_anchor=(.5, .012), ncols=4, handlelength=1.1, handleheight=.75, columnspacing=2)
    fig.savefig(OUT / "fig1.pdf")


def fig2():
    """Selected threshold, recall and specificity of the U-Net against training and validation prevalence."""
    points = pd.read_csv(RESULTS / "operating_points.csv", dtype={"rule": str})
    columns = [("training", "training_prevalence", "(a) Training",
                [("0.5", ORANGE, "s", "--", "threshold 0.5"), ("F1", GREEN, "^", "-", "re-tuned on F1")]),
               ("validation", "validation_prevalence", "(b) Validation",
                [("F1", BLUE, "o", "-", "tuned on F1"), ("J", PURPLE, "D", "--", "tuned on $J$")])]
    side, gap, left, right, top, bottom = 1.31, .16, .63, .08, .22, .79  # square panels and margins in inches
    width, height = left + 2 * side + gap + right, top + 3 * side + 2 * gap + bottom
    fig, axes = plt.subplots(3, 2, figsize=(width, height), sharex=True, sharey="row")
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - top / height, bottom=bottom / height,
                        wspace=gap / side, hspace=gap / side)
    for col, (varied, x, title, lines) in enumerate(columns):
        for rule, color, marker, style, label in lines:
            d = points[(points.varied == varied) & (points.rule == rule)].sort_values(x)
            for row, outcome in enumerate(("threshold", "recall", "specificity")):
                axes[row, col].plot(d[x], d[outcome], color=color, marker=marker, ms=4.5, lw=1.2, ls=style, label=label)
        axes[0, col].set_title(title, pad=4)
        axes[2, col].set_xlabel(r"Prevalence (\%)")
        axes[2, col].legend(loc="upper center", bbox_to_anchor=(.5, -.37 / side), handlelength=1.7,
                            handletextpad=.4, labelspacing=.2)
    for ax in axes.flat:
        ax.grid(color="#e4e4e4", lw=.5)
        ax.set_axisbelow(True)
    axes[0, 0].set(ylabel="Threshold", ylim=(0, .75), yticks=[0, .2, .4, .6], xlim=(0, 46), xticks=[0, 10, 20, 30, 40])
    axes[1, 0].set(ylabel="Recall", ylim=(.65, .96), yticks=[.7, .8, .9])
    axes[2, 0].set(ylabel="Specificity", ylim=(.91, 1), yticks=[.92, .94, .96, .98, 1])
    for ax in axes[:, 0]:
        ax.yaxis.set_label_coords(-.42 / side, .5)
    fig.savefig(OUT / "fig2.pdf")


def table1():
    """Rows of Table I: changes in recall and specificity with 95 % intervals."""
    changes = pd.read_csv(RESULTS / "changes.csv").query("used_in == 'Table I'")
    titles = {"training prevalence 8.4 to 30.2 %, threshold 0.5": r"Training prevalence, 8.4 to 30.2\,\% (threshold 0.5)",
              "training prevalence 8.4 to 30.2 %, re-tuned": r"Training prevalence, 8.4 to 30.2\,\% (re-tuned)",
              "validation prevalence 8.4 to 30.2 %, F1": r"Validation prevalence, 8.4 to 30.2\,\% (tuned on F1)",
              "tuning metric F1 to J at 10 %": r"Tuning metric, F1 to $J$ (at 10\,\% validation prevalence)"}

    def number(v, sign=""):
        text = f"{v:{sign}.3f}"
        return "0.000" if float(text) == 0 else text.replace("-", r"\textminus{}")

    changes = changes.set_index(["comparison", "model", "outcome"])
    block = r"r@{\extracolsep{4pt}}r@{\extracolsep{2pt}}r"  # change, lower and upper limit
    lines = [r"\setlength{\tabcolsep}{0pt}",
             rf"\begin{{tabular*}}{{\columnwidth}}{{@{{}}l@{{\extracolsep{{\fill}}}}{block}@{{\extracolsep{{\fill}}}}{block}@{{}}}}",
             r"\toprule", r" & \multicolumn{3}{c}{Recall} & \multicolumn{3}{c}{Specificity} \\", r"\cmidrule{2-4}\cmidrule{5-7}"]
    for i, (comparison, title) in enumerate(titles.items()):
        if i:
            lines.append(r"\addlinespace[4pt]")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for model, name in MODELS.items():
            cells = [name.replace("Random forest", "Forest")]
            for outcome in ("recall", "specificity"):
                r = changes.loc[(comparison, model, outcome)]
                cells += [number(r.change, "+"), f"[{number(r.lower)},", f"{number(r.upper)}]"]
            lines.append(r"\hspace{3pt}" + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (OUT / "table1.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig1()
    fig2()
    table1()
    print(f"written to {OUT}")
