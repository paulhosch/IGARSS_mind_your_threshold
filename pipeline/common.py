"""Settings and helpers shared by the pipeline scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

TILE_PIXELS = 224 * 224
DRY, PERMANENT_WATER, FLOOD, NO_DATA = 0, 1, 2, 3  # classes of the Kuro Siwo masks

# Event split of the Kuro Siwo benchmark. Both held-out groups together are the test floods of the paper.
BENCHMARK_VALIDATION = {514, 559, 279, 520, 437, 1111003, 1111008}
BENCHMARK_TEST = {321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013}
ALMOST_NO_FLOOD = "1111003"      # left out of tuning and scoring
FLOODVIT_PRETRAINING = "205"     # part of FloodViT's pretraining, so left out for FloodViT

# Training runs: run name -> target training prevalence. None keeps the prevalence of the tiles that are used.
# "prev30" has the prevalence of the tiles with at least 2 % flood, but uses all tiles. "dropped" uses only those tiles.
RUNS = {"prev05": .05, "prev08": None, "prev10": .10, "prev20": .20, "prev30": "kept", "prev43": .43, "dropped": None}
MIN_FLOOD = 2.0  # percent of the tile

# Scores are log odds, log(p_water / p_dry), in 1,000 equal bins from -12 to 12. Bin 500 starts at p = 0.5.
N_BINS, SCORE_LIMIT = 1000, 12.0


def tile_pools(tiles):
    """Indices of all training tiles and of the tiles with at least 2 % flood."""
    flood_percent = 100 * tiles.flood / TILE_PIXELS
    return {"all": np.arange(len(tiles)), "kept": np.flatnonzero(flood_percent >= MIN_FLOOD)}


def prevalence(tiles, index):
    """Flooded pixels among all flooded and dry pixels of these tiles."""
    flood, dry = tiles.flood.values[index].sum(), tiles.dry.values[index].sum()
    return flood / (flood + dry)


def run_settings(name, tiles):
    """Tiles used by a run, their prevalence and the prevalence it is trained at."""
    pools = tile_pools(tiles)
    index = pools["kept" if name == "dropped" else "all"]
    own = prevalence(tiles, index)
    target = {None: own, "kept": prevalence(tiles, pools["kept"])}.get(RUNS[name], RUNS[name])
    return index, own, target


def load_test(data):
    """Test tiles: images, masks and one row per tile (event, tile id)."""
    data = Path(data)
    return (np.load(data / "test_x.npy", mmap_mode="r"), np.load(data / "test_y.npy", mmap_mode="r"),
            pd.read_csv(data / "test.csv", dtype={"event": str}))


def save_histograms(folder, model, run, seed, events, counts):
    """Store counts (events x tile group x class x bin) for the floods this model is scored on.

    Tile group 0 holds tiles under 2 % flood, group 1 the others.
    """
    leave_out = {ALMOST_NO_FLOOD} | ({FLOODVIT_PRETRAINING} if model == "floodvit" else set())
    keep = [i for i, e in enumerate(events) if e not in leave_out and counts[i, :, FLOOD].sum() > 0]
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(folder) / f"{model}_{run}_seed{seed}.npz", floods=np.array(events)[keep],
                        flood=counts[keep][:, :, FLOOD].astype(np.uint32), dry=counts[keep][:, :, DRY].astype(np.uint32))
