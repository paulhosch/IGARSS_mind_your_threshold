"""Tune thresholds on the stored score histograms and write the result tables of the paper.

Reads  data/histograms/<model>_<training>_seed<k>.npz
Writes results/operating_points.csv  U-Net threshold, recall and specificity (Fig. 2)
       results/changes.csv           changes with 95 % intervals (Table I, Sections IV-A and IV-D)
       results/auc.csv               area under the ROC curve (Section IV-A)

Each flood is mapped with the threshold that gives the best mean metric over the other floods
(leave-one-flood-out cross-validation). Results are averaged over seeds and floods, with equal
weight for each flood. Intervals come from 2,000 resamples of the floods, with thresholds
chosen again in each resample.

Usage: python analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HISTOGRAMS = ROOT / "data" / "histograms"
RESULTS = ROOT / "results"

MODELS = ("unet", "floodvit", "rf")
SEEDS = (0, 1, 2)
# run name -> training prevalence in percent, all tiles kept
TRAINING = {"prev05": 5.0, "prev08": 8.4, "prev10": 10.0, "prev20": 20.0, "prev30": 30.2, "prev43": 43.0}
VALIDATION = (0.05, 0.10, 0.20, 0.43)  # validation prevalences in Fig. 2
ALL_TILES, KEPT_TILES = 0.0838, 0.3020  # prevalence of all training tiles and of those with at least 2 % flood

# Scores are log odds, log(p_water / p_dry), in 1,000 equal bins from -12 to 12. Bin 500 starts at p = 0.5.
N_BINS, SCORE_LIMIT = 1000, 12.0
BIN_AT_HALF = N_BINS // 2
RESAMPLES = 2000


def bin_to_threshold(b):
    """Lower edge of a score bin, as a probability."""
    return 1 / (1 + np.exp(SCORE_LIMIT - b / N_BINS * 2 * SCORE_LIMIT))


def share_above(hist):
    """Share of pixels with a score in this bin or a higher one."""
    return hist[..., ::-1].cumsum(-1)[..., ::-1] / hist.sum(-1, keepdims=True)


def metric_curve(name, recall, false_alarms, prevalence=None):
    """F1 at a given prevalence, or Youden's J, at every threshold. false_alarms = 1 - specificity."""
    if name == "J":
        return recall - false_alarms
    tp, fp, fn = prevalence * recall, (1 - prevalence) * false_alarms, prevalence * (1 - recall)
    return 2 * tp / (2 * tp + fp + fn)


class Run:
    """Recall and false-alarm rate (1 - specificity) of one training run at every threshold.

    Arrays have the shape seeds x floods x bins. "all" uses all tiles, "kept" only tiles with at least 2 % flood.
    """

    def __init__(self, model, training):
        files = [np.load(HISTOGRAMS / f"{model}_{training}_seed{s}.npz") for s in SEEDS]
        self.floods = list(files[0]["floods"])
        self.n = len(self.floods)
        flood = np.stack([f["flood"] for f in files]).astype(float)  # seeds x floods x (under 2 %, at least 2 %) x bins
        dry = np.stack([f["dry"] for f in files]).astype(float)
        self.recall, self.false_alarms, self.prevalence = {}, {}, {}
        for tiles, f, d in (("all", flood.sum(2), dry.sum(2)), ("kept", flood[:, :, 1], dry[:, :, 1])):
            self.recall[tiles], self.false_alarms[tiles] = share_above(f), share_above(d)
            self.prevalence[tiles] = (f.sum(-1) / (f.sum(-1) + d.sum(-1)))[0]  # of each flood

    def curve(self, metric, prevalence=None, tiles="all"):
        """Metric at every threshold. The prevalence can be one number or one per flood."""
        if prevalence is not None:
            prevalence = np.reshape(prevalence, (1, -1, 1))
        return metric_curve(metric, self.recall[tiles], self.false_alarms[tiles], prevalence)

    def at_bins(self, weights, bins):
        """Mean threshold, recall and specificity when flood i of seed k uses bins[k][i]."""
        i, rows = np.arange(self.n), []
        for k, b in enumerate(bins):
            rows.append((weights @ bin_to_threshold(b), weights @ self.recall["all"][k][i, b],
                         weights @ (1 - self.false_alarms["all"][k][i, b])))
        return np.mean(rows, 0) / weights.sum()

    def tuned_bins(self, curve, weights):
        """Best threshold of the other floods, for every seed and flood."""
        return [(weights @ c - weights[:, None] * c).argmax(1) for c in curve]

    def tuned(self, curve, weights):
        return self.at_bins(weights, self.tuned_bins(curve, weights))

    def fixed(self, weights):
        """Operating point at a threshold of 0.5."""
        return self.at_bins(weights, np.full((len(SEEDS), self.n), BIN_AT_HALF))

    def auc(self):
        """Area under the ROC curve, averaged over seeds and floods."""
        end = np.zeros((len(SEEDS), self.n, 1))
        y = np.concatenate([self.recall["all"], end], -1)
        x = np.concatenate([self.false_alarms["all"], end], -1)
        return -(np.diff(x) * (y[..., 1:] + y[..., :-1]) / 2).sum(-1).mean()


def interval(change, n):
    """Estimate and 95 % interval of a change, from resamples of the n floods."""
    rng = np.random.default_rng(0)
    draws = rng.multinomial(n, np.ones(n) / n, RESAMPLES + 50).astype(float)
    draws = [w for w in draws if (w > 0).sum() > 2][:RESAMPLES]
    values = np.array([change(w) for w in draws])
    return change(np.ones(n)), np.percentile(values, 2.5, 0), np.percentile(values, 97.5, 0)


def operating_points(run_of):
    """U-Net operating points for the six training and the four validation prevalences."""
    rows = []

    def add(varied, training, validation, rule, point):
        threshold, recall, specificity = point
        rows.append(dict(varied=varied, training_prevalence=training, validation_prevalence=validation, rule=rule,
                         threshold=threshold, recall=recall, specificity=specificity))

    for name, prevalence in TRAINING.items():
        run = run_of["unet", name]
        w = np.ones(run.n)
        add("training", prevalence, None, "0.5", run.fixed(w))
        add("training", prevalence, 10, "F1", run.tuned(run.curve("F1", 0.10), w))
    run = run_of["unet", "prev08"]
    w = np.ones(run.n)
    for metric in ("F1", "J"):
        for prevalence in VALIDATION:
            add("validation", 8.4, round(100 * prevalence), metric, run.tuned(run.curve(metric, prevalence), w))
    return pd.DataFrame(rows)


def changes(run_of):
    """Changes in recall and specificity, each as (section or table, comparison, model, function of the flood weights)."""
    tests = []
    for model in MODELS:
        runs = {t: run_of[model, t] for t in (*TRAINING, "dropped")}
        f1_10 = {t: run.curve("F1", 0.10) for t, run in runs.items()}
        base = runs["prev08"]
        low, high = base.curve("F1", ALL_TILES), base.curve("F1", KEPT_TILES)
        j = base.curve("J")

        def fixed(a, b, runs=runs):
            return lambda w: (runs[b].fixed(w) - runs[a].fixed(w))[1:]

        def retuned(a, b, runs=runs, f1_10=f1_10):
            return lambda w: (runs[b].tuned(f1_10[b], w) - runs[a].tuned(f1_10[a], w))[1:]

        def curves(a, b, run=base):
            return lambda w: (run.tuned(b, w) - run.tuned(a, w))[1:]

        tests += [
            ("Table I", "training prevalence 8.4 to 30.2 %, threshold 0.5", model, fixed("prev08", "prev30")),
            ("Table I", "training prevalence 8.4 to 30.2 %, re-tuned", model, retuned("prev08", "prev30")),
            ("Table I", "validation prevalence 8.4 to 30.2 %, F1", model, curves(low, high)),
            ("Table I", "tuning metric F1 to J at 10 %", model, curves(f1_10["prev08"], j)),
            ("Section IV-A", "training prevalence 5 to 43 %, re-tuned", model, retuned("prev05", "prev43")),
            ("Section IV-D", "training tiles under 2 % flood dropped, re-tuned", model, retuned("prev08", "dropped"))]

    # Dropping validation tiles changes their prevalence and their dry land. Both are varied separately here.
    unet = run_of["unet", "prev08"]
    curve = {(tiles, share): unet.curve("F1", unet.prevalence[share], tiles)
             for tiles in ("all", "kept") for share in ("all", "kept")}

    def dropped(w):
        return (unet.tuned(curve["kept", "kept"], w) - unet.tuned(curve["all", "all"], w))[1:]

    def prevalence_only(w):
        """Effect of the higher prevalence, averaged over the dry land of all tiles and of the kept tiles."""
        point = {k: unet.tuned(c, w) for k, c in curve.items()}
        return ((point["all", "kept"] - point["all", "all"] + point["kept", "kept"] - point["kept", "all"]) / 2)[1:]

    tests += [("Section IV-D", "validation tiles under 2 % flood dropped, F1", "unet", dropped),
              ("Section IV-D", "same rise in validation prevalence alone, F1", "unet", prevalence_only)]

    rows = []
    for where, comparison, model, change in tests:
        estimate, lower, upper = interval(change, run_of[model, "prev08"].n)
        for i, outcome in enumerate(("recall", "specificity")):
            rows.append(dict(used_in=where, comparison=comparison, model=model, outcome=outcome,
                             change=estimate[i], lower=lower[i], upper=upper[i]))
    order = ["Table I", "Section IV-A", "Section IV-D"]
    return pd.DataFrame(rows).sort_values("used_in", key=lambda c: c.map(order.index), kind="stable")


def main():
    run_of = {(m, t): Run(m, t) for m in MODELS for t in (*TRAINING, "dropped")}
    RESULTS.mkdir(exist_ok=True)
    tables = {"operating_points": operating_points(run_of), "changes": changes(run_of),
              "auc": pd.DataFrame([dict(model=m, training_prevalence=p, auc=run_of[m, t].auc())
                                   for m in MODELS for t, p in TRAINING.items()])}
    for name, table in tables.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6f")
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
