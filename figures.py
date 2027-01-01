"""Draw Figs. 1 and 2 and write Table I of the paper. Run analysis.py first.

Writes figures/fig1.pdf, figures/fig2.pdf and figures/table1.tex. Needs the free font Liberation
Serif (same widths as Times).
Usage: python figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from analysis import Run

ROOT = Path(__file__).resolve().parent
RESULTS, OUT = ROOT / "results", ROOT / "figures"
PAGE_WIDTH, COLUMN_WIDTH = 7.16, 3.49  # inches

BLUE, ORANGE, DARK = "#1f6fa8", "#cf4a1c", "#14202e"
MODELS = {"unet": "U-Net", "floodvit": "FloodViT", "rf": "Random forest"}

FONT = "Liberation Serif"
matplotlib.font_manager.findfont(FONT, fallback_to_default=False)  # stop here if the font is missing
plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "pdf.fonttype": 42,
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.linewidth": .6, "axes.labelpad": 2,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.borderaxespad": 0})


def fig1():
    """One tile mapped by the same U-Net (seed 0) with the threshold tuned on F1 at 5, 20 and 43 % prevalence and on J."""
    tile = np.load(ROOT / "data" / "fig1_tile" / "tile.npz")
    label, score_bin = tile["label"], tile["score_bin"]  # label: 0 dry, 1 permanent water, 2 flood
    run = Run("unet", "prev08")
    flood_id = run.floods.index(str(tile["flood"]))

    color = {"dry": "#f3f4f5", "found": "#6db3e0", "missed": DARK, "false": ORANGE, "permanent": "#cfd3d6"}
    names = {"found": "flood found", "missed": "flood missed", "false": "false alarm", "permanent": "permanent water"}

    def paint(mapped):
        image = np.empty((*label.shape, 3))
        image[:] = to_rgb(color["dry"])
        image[(label == 2) & mapped] = to_rgb(color["found"])
        image[(label == 2) & ~mapped] = to_rgb(color["missed"])
        image[(label == 0) & mapped] = to_rgb(color["false"])
        image[label == 1] = to_rgb(color["permanent"])
        return image

    grey = np.clip((tile["vv"].astype(float) - 60) / 160, 0, 1)
    images, scores = [np.repeat(grey[..., None], 3, 2), paint(label == 2)], []
    for metric, prevalence in (("F1", .05), ("F1", .20), ("F1", .43), ("J", None)):
        mapped = score_bin >= run.tuned_bins(run.curve(metric, prevalence), np.ones(run.n))[0][flood_id]
        images.append(paint(mapped))
        scores.append((mapped[label == 2].mean(), 1 - mapped[label == 0].mean()))  # recall, specificity
    tile_prevalence = (label == 2).sum() / (label != 1).sum()  # permanent water is excluded

    height, gap, n = 2.30, .05, len(images)  # inches
    side = (PAGE_WIDTH - .12 - (n - 1) * gap) / n
    lefts = [i * (side + gap) + (.06 if i > 1 else 0) + (.06 if i > 4 else 0) for i in range(n)]
    fig = plt.figure(figsize=(PAGE_WIDTH, height))

    def text(x, y, content, ha="center"):
        return fig.text(x / PAGE_WIDTH, y / height, content, va="baseline", ha=ha)

    def line(x0, x1, y, width):
        fig.add_artist(plt.Line2D([x0 / PAGE_WIDTH, x1 / PAGE_WIDTH], [y / height] * 2, color="black", lw=width,
                                  solid_capstyle="butt"))

    titles = ("Sentinel-1 VV", f"prevalence {100 * tile_prevalence:.0f}\u2009%", "5\u2009%", "20\u2009%", "43\u2009%", "Tuned on $J$")
    for x, image, title in zip(lefts, images, titles):
        ax = fig.add_axes([x / PAGE_WIDTH, .72 / height, side / PAGE_WIDTH, side / height])
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.imshow(image, interpolation="none")
        text(x + side / 2, .77 + side, title)
    text(lefts[1] + side / 2, 1.01 + side, "Reference")
    text((lefts[2] + lefts[4] + side) / 2, 1.01 + side, "Tuned on F1 at a validation prevalence of")
    line(lefts[2], lefts[4] + side, .96 + side, .6)
    bar = side * 100 / label.shape[1]  # 100 pixels of 10 m
    line((side - bar) / 2, (side + bar) / 2, .64, 1.6)
    text(side / 2, .465, "1 km")
    text(lefts[1] + side, .55, "Recall", "right")
    text(lefts[1] + side, .37, "Specificity", "right")
    for x, (recall, specificity) in zip(lefts[2:], scores):
        text(x + side / 2, .55, f"{recall:.2f}")
        text(x + side / 2, .37, f"{specificity:.2f}")

    # Centred legend
    fig.canvas.draw()
    entries = [(k, text(0, .05, name, "left")) for k, name in names.items()]
    widths = [.18 + t.get_window_extent().width / fig.dpi for _, t in entries]
    x = (PAGE_WIDTH - sum(widths) - 3 * .28) / 2
    for (k, t), width in zip(entries, widths):
        fig.patches.append(Rectangle((x / PAGE_WIDTH, .04 / height), .13 / PAGE_WIDTH, .11 / height, fc=color[k],
                                     transform=fig.transFigure))
        t.set_x((x + .18) / PAGE_WIDTH)
        x += width + .28
    fig.savefig(OUT / "fig1.pdf")


def fig2():
    """Mean threshold, recall and specificity of the U-Net against training and validation prevalence."""
    points = pd.read_csv(RESULTS / "operating_points.csv", dtype={"rule": str})
    dash = (0, (4, 2))
    look = {"0.5": dict(color=ORANGE, marker="s", ms=4.2, ls=dash, zorder=2.5, label="threshold 0.5"),
            "F1": dict(color=BLUE, marker="o", ms=4.6, zorder=3, label="tuned on F1"),
            "J": dict(color=DARK, marker="D", ms=5.6, mfc="white", mew=1.1, ls=dash, zorder=2.5, label="tuned on $J$")}
    left, right, top, bottom, gap = .62, .08, .22, .70, .30  # inches
    side = (COLUMN_WIDTH - left - right - gap) / 2  # square panels
    height = top + 3 * side + 2 * gap + bottom
    fig, axes = plt.subplots(3, 2, figsize=(COLUMN_WIDTH, height), sharex=True, sharey="row")
    fig.subplots_adjust(left=left / COLUMN_WIDTH, right=1 - right / COLUMN_WIDTH, top=1 - top / height,
                        bottom=bottom / height, wspace=gap / side, hspace=gap / side)
    handles = {}
    for col, (varied, rules) in enumerate((("training", ("0.5", "F1")), ("validation", ("F1", "J")))):
        x = f"{varied}_prevalence"
        for rule in rules:
            d = points[(points.varied == varied) & (points.rule == rule)].sort_values(x)
            for ax, outcome in zip(axes[:, col], ("threshold", "recall", "specificity")):
                handles[rule], = ax.plot(d[x], d[outcome], lw=1.2, clip_on=False, **look[rule])
        axes[2, col].set_xlabel("Prevalence (%)")
        fig.text((left + col * (side + gap) + side / 2) / COLUMN_WIDTH, 1 - .135 / height,
                 rf"$\mathbf{{{'ab'[col]}}}$  {varied.capitalize()}", ha="center")
    # Three equal steps on every axis, so the grid cells are squares
    for row, name, limits in zip(axes, ("Threshold", "Recall", "Specificity"), ((0, .75), (.65, .95), (.91, 1))):
        row[0].set(ylabel=name, ylim=limits, yticks=np.linspace(*limits, 4), xlim=(0, 45), xticks=range(0, 46, 15))
        row[0].yaxis.set_major_formatter("{x:.2f}")
        row[0].yaxis.set_label_coords(-.48 / side, .5)
        for ax in row:
            ax.grid(color="#e2e5e8", lw=.6)
            ax.set_axisbelow(True)
    fig.legend(handles=[handles[r] for r in ("0.5", "F1", "J")], loc="lower center", bbox_to_anchor=(.5, .03 / height),
               ncols=3, handlelength=2, handletextpad=.4, columnspacing=1.1, borderpad=0)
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
