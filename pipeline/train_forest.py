"""Train the random forest at every training prevalence and store score histograms (CPU).

Each forest gets 100,000 pixels, drawn from the tiles of its run at the run's training prevalence. It has 150 trees
with at least 5 pixels per leaf and separates flood from dry land. Permanent water and missing data are left out.
Features (16): VV and VH in dB of the image after the flood and of both earlier images, each as 3 x 3 and 9 x 9 mean,
and the difference between the image after the flood and the mean of the earlier two.
Each test flood is scored on about 400,000 sampled pixels, with the same number from every tile.

Usage: python pipeline/train_forest.py --tiles data/tiles
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import DRY, FLOOD, MIN_FLOOD, N_BINS, RUNS, SCORE_LIMIT, load_test, run_settings, save_histograms

TRAINING_PIXELS = 100_000
TEST_PIXELS = 400_000  # per flood
# The random draws of a run start from 100 * offset + seed.
SEED_OFFSET = {"prev08": 0, "prev30": 1, "dropped": 3, "prev05": 4, "prev10": 5, "prev20": 6, "prev43": 7}


def box_mean(a, radius):
    """Mean over a square window, with repeated edge pixels."""
    k = 2 * radius + 1
    total = np.pad(np.pad(a, radius, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (total[k:, k:] - total[:-k, k:] - total[k:, :-k] + total[:-k, :-k]) / k / k


def features(tile, pixels):
    """Features of the given pixels of one tile, and whether all six images are valid there."""
    a = np.nan_to_num(tile.astype(np.float64), nan=0, posinf=0, neginf=0)
    valid = np.all(np.isfinite(tile) & (tile > 0), 0).ravel()[pixels]
    db = np.stack([10 * np.log10(np.maximum(box_mean(a[band], radius).ravel()[pixels], 1e-6))
                   for band in range(6) for radius in (1, 4)], 1)
    change = db[:, :4] - .5 * (db[:, 4:8] + db[:, 8:12])
    return np.concatenate([db, change], 1).astype(np.float32), valid


def training_features(job, folder):
    tile, pixels = job
    return features(np.load(folder / "train_x.npy", mmap_mode="r")[tile], pixels)


def test_features(job, folder):
    """Features and flood labels of n sampled pixels of one test tile."""
    tile, n = job
    label = np.load(folder / "test_y.npy", mmap_mode="r")[tile].ravel()
    candidates = np.flatnonzero((label == DRY) | (label == FLOOD))
    if len(candidates) == 0:
        return np.zeros((0, 16), np.float32), np.zeros(0, bool)
    pixels = np.random.default_rng(tile).choice(candidates, min(n, len(candidates)), replace=False)
    x, valid = features(np.load(folder / "test_x.npy", mmap_mode="r")[tile], pixels)
    return x[valid], label[pixels][valid] == FLOOD


def draw_training_pixels(run, seed, tiles, masks):
    """100,000 pixels at the run's prevalence. Tiles are drawn in proportion to their pixels of the class."""
    index, _, target = run_settings(run, tiles)
    rng = np.random.default_rng(100 * SEED_OFFSET[run] + seed)
    n_flood = round(TRAINING_PIXELS * target)
    parts = []
    for label, column, n in ((FLOOD, "flood", n_flood), (DRY, "dry", TRAINING_PIXELS - n_flood)):
        weight = tiles[column].values[index]
        parts.append(pd.DataFrame(dict(label=label, tile=rng.choice(index, n, p=weight / weight.sum()), u=rng.random(n))))
    drawn = pd.concat(parts, ignore_index=True).sort_values("tile", kind="stable").reset_index(drop=True)
    pixel = np.empty(len(drawn), int)
    for tile, rows in drawn.groupby("tile"):
        mask = np.asarray(masks[tile]).ravel()
        for label, same in rows.groupby("label"):
            candidates = np.flatnonzero(mask == label)
            pixel[same.index] = candidates[(same.u.values * len(candidates)).astype(int)]
    return drawn.assign(pixel=pixel)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, default=Path("data/tiles"), help="output of prepare.py")
    parser.add_argument("--out", type=Path, default=Path("data/histograms"))
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    tiles, masks = pd.read_csv(args.tiles / "train.csv"), np.load(args.tiles / "train_y.npy", mmap_mode="r")
    _, _, test = load_test(args.tiles)
    per_tile = np.minimum(5000, np.ceil(TEST_PIXELS / test.event.map(test.event.value_counts()))).astype(int)
    kept = (100 * test.flood / 224 ** 2 >= MIN_FLOOD).astype(int).values
    events, event = np.unique(test.event.values.astype(str), return_inverse=True)
    with Pool(args.workers) as pool:
        parts = pool.map(partial(test_features, folder=args.tiles), list(enumerate(per_tile)), chunksize=32)
        test_x = np.concatenate([p[0] for p in parts])
        is_flood = np.concatenate([p[1] for p in parts])
        size = [len(p[1]) for p in parts]
        event, kept = np.repeat(event, size), np.repeat(kept, size)
        for run in args.runs:
            for seed in args.seeds:
                drawn = draw_training_pixels(run, seed, tiles, masks)
                jobs = [(tile, rows.pixel.values) for tile, rows in drawn.groupby("tile")]
                parts = pool.map(partial(training_features, folder=args.tiles), jobs, chunksize=64)
                x, valid = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
                forest = RandomForestClassifier(150, min_samples_leaf=5, n_jobs=args.workers, random_state=seed)
                forest.fit(x[valid], drawn.label.values[valid] == FLOOD)
                p = np.clip(forest.predict_proba(test_x)[:, 1], 1e-6, 1 - 1e-6)
                bins = ((np.log(p / (1 - p)) + SCORE_LIMIT) / (2 * SCORE_LIMIT) * N_BINS).astype(int)
                counts = np.zeros((len(events), 2, 3, N_BINS))
                np.add.at(counts, (event, kept, np.where(is_flood, FLOOD, DRY), np.clip(bins, 0, N_BINS - 1)), 1)
                save_histograms(args.out, "rf", run, seed, list(events), counts)
                print(f"rf {run} seed {seed}: {valid.sum()} training pixels", flush=True)


if __name__ == "__main__":
    main()
