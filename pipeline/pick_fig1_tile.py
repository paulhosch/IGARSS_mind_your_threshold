"""Pick the tile of Fig. 1 by a fixed rule and store it in data/fig1_tile/.

Candidates are all tiles of the 15 test floods with at least 10 % flood, no missing pixels, under 10 % permanent water
and over 30 % dry land (1,535 tiles). Each is mapped by the U-Net trained at 8.4 % (seed 0) with the thresholds tuned on
F1 at 5 % and at 43 % prevalence. The tile whose recall and false-alarm rate (1 - specificity) are closest to the
averages over all floods and seeds is chosen. Each difference is divided by its standard deviation over the candidates.

Usage: python pipeline/pick_fig1_tile.py --tiles data/tiles --checkpoint checkpoints/unet_prev08_seed0.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch

from common import ALMOST_NO_FLOOD, DRY, FLOOD, N_BINS, PERMANENT_WATER, SCORE_LIMIT, TILE_PIXELS, load_test

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import Run  # noqa: E402

MEAN, STD, CLAMP = [.0953, .0264], [.0427, .0215], .15


@torch.no_grad()
def score_bins(model, x):
    """Score bin of every pixel of a batch of tiles."""
    mean, std = (torch.tensor(v * 3).view(1, 6, 1, 1) for v in (MEAN, STD))
    logits = model((torch.nan_to_num(torch.clamp(x, 0, CLAMP), CLAMP) - mean) / std)
    score = (torch.logsumexp(logits[:, PERMANENT_WATER:], 1) - logits[:, DRY]).numpy()
    return np.clip(np.floor((score + SCORE_LIMIT) / (2 * SCORE_LIMIT) * N_BINS), 0, N_BINS - 1).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, default=Path("data/tiles"), help="output of prepare.py")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/unet_prev08_seed0.pt"))
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "fig1_tile")
    args = parser.parse_args()

    images, masks, test = load_test(args.tiles)
    share = test[["dry", "permanent", "flood", "nodata"]] / TILE_PIXELS
    pool = np.flatnonzero((share.flood >= .10) & (share.nodata == 0) & (share.permanent < .10) & (share.dry > .30)
                          & (test.event != ALMOST_NO_FLOOD))
    model = smp.Unet("resnet50", encoder_weights=None, in_channels=6, classes=3)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    run = Run("unet", "prev08")
    ones = np.ones(run.n)
    curves = [run.curve("F1", prevalence) for prevalence in (.05, .43)]
    thresholds = [run.tuned_bins(c, ones)[0] for c in curves]
    _, *target_5 = run.tuned(curves[0], ones)
    _, *target_43 = run.tuned(curves[1], ones)
    values = np.empty((len(pool), 4))
    for start in range(0, len(pool), 16):
        batch = pool[start:start + 16]
        bins = score_bins(model, torch.from_numpy(np.array(images[batch])).float())
        for k, (tile, b) in enumerate(zip(batch, bins), start):
            flood = run.floods.index(test.event[tile])
            for a, threshold in enumerate(thresholds):
                mapped = b >= threshold[flood]
                values[k, 2 * a] = mapped[masks[tile] == FLOOD].mean()
                values[k, 2 * a + 1] = 1 - mapped[masks[tile] == DRY].mean()
    gap = (((values - [*target_5, *target_43]) / values.std(0, ddof=1)) ** 2).mean(1)
    best = pool[gap.argmin()]

    vv = np.array(images[best, 0]).astype(np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "tile.npz", flood=test.event[best], tile=test.tile[best], label=masks[best],
                        score_bin=score_bins(model, torch.from_numpy(np.array(images[[best]])).float())[0],
                        vv=np.clip((10 * np.log10(np.maximum(vv, 1e-4)) + 30) * 8, 0, 255).astype(np.uint8))
    print(f"{len(pool)} candidates, chosen: flood {test.event[best]}, tile {test.tile[best]}")


if __name__ == "__main__":
    main()
