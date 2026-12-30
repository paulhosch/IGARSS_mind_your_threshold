"""Train the U-Net or the FloodViT decoder at one or more training prevalences and store score histograms.

All tiles are kept and the dry pixels are weighted in the cross-entropy loss to reach the training prevalence.
Only the run "dropped" leaves out tiles under 2 % flood, without weighting. Every run sees the same number of tiles,
uses Adam with a cosine schedule to zero, and keeps the last checkpoint (no early stopping).

The training tiles (U-Net) or their encoder features (FloodViT) are kept on the GPU, about 30 GB.

Usage: python pipeline/train_networks.py unet --tiles data/tiles
       python pipeline/train_networks.py floodvit --tiles data/tiles --kurosiwo KuroSiwo --weights floodvit.pt
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (DRY, FLOOD, MIN_FLOOD, N_BINS, NO_DATA, PERMANENT_WATER, RUNS, SCORE_LIMIT, load_test,
                    run_settings, save_histograms)

DEVICE = "cuda"
MEAN, STD, CLAMP = [.0953, .0264], [.0427, .0215], .15  # per VV and VH, as in the Kuro Siwo benchmark
TILES_SHOWN = 429_240
BATCH = {"unet": 128, "floodvit": 32}
WEIGHT_DECAY = {"unet": 0., "floodvit": 1e-4}


def scale(x):
    mean, std = (torch.tensor(v * 3, device=x.device).view(1, 6, 1, 1) for v in (MEAN, STD))
    return (torch.nan_to_num(torch.clamp(x.float(), 0, CLAMP), CLAMP) - mean) / std


def encode(encoder, x):
    """Features of the frozen FloodViT encoder, as a 14 x 14 map."""
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        f = encoder(scale(x))
    return f.float().transpose(1, 2).reshape(len(x), 1024, 14, 14)


def new_model(kind, seed):
    torch.manual_seed(seed)
    if kind == "unet":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet50", encoder_weights="imagenet", in_channels=6, classes=3).to(DEVICE)
    from models.model_utilities import Decoder  # from the Kuro Siwo repository
    return Decoder(1024, 3).to(DEVICE)


def load_to_gpu(images, encoder):
    """All training tiles, or their encoder features, in half precision."""
    store = None
    for i in range(0, len(images), 512):
        x = torch.from_numpy(np.array(images[i:i + 512])).to(DEVICE)
        if encoder is not None:
            x = torch.cat([encode(encoder, part) for part in x.split(128)]).half()
        if store is None:
            store = torch.empty((len(images), *x.shape[1:]), dtype=torch.half, device=DEVICE)
        store[i:i + 512] = x
    return store


def train(kind, seed, x, y, index, dry_weight, steps):
    model, batch = new_model(kind, seed), BATCH[kind]
    rng = np.random.default_rng(seed)
    epochs = math.ceil(steps * batch / len(index))
    order = np.concatenate([rng.permutation(index) for _ in range(epochs)])[:steps * batch]
    order = torch.from_numpy(order).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY[kind])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    weight = torch.tensor([dry_weight, 1., 1.], device=DEVICE, dtype=torch.float32)
    model.train()
    for step in range(steps):
        b = order[step * batch:(step + 1) * batch]
        inputs = scale(x[b]) if kind == "unet" else x[b].float()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            logits = model(inputs)
        loss = F.cross_entropy(logits.float(), y[b].long(), weight=weight, ignore_index=NO_DATA)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"  step {step} loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def score_histograms(model, encoder, images, masks, events):
    """Pixels per event, tile group (under or at least 2 % flood), class and score bin."""
    model.eval()
    names = sorted(events.unique())
    code = torch.tensor([names.index(e) for e in events], device=DEVICE)
    counts = torch.zeros(len(names) * 2, 3 * N_BINS, dtype=torch.float64, device=DEVICE)
    for i in range(0, len(images), 128):
        x = torch.from_numpy(np.array(images[i:i + 128])).to(DEVICE)
        y = torch.from_numpy(np.array(masks[i:i + 128])).to(DEVICE).long()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            logits = model(scale(x) if encoder is None else encode(encoder, x))
        logits = logits.float()
        score = torch.logsumexp(logits[:, PERMANENT_WATER:], 1) - logits[:, DRY]
        bins = ((score + SCORE_LIMIT) / (2 * SCORE_LIMIT) * N_BINS).floor().clamp(0, N_BINS - 1).long()
        kept = ((y == FLOOD).float().mean((1, 2)) * 100 >= MIN_FLOOD).long()
        tile = torch.zeros(len(x), 3 * N_BINS, device=DEVICE)
        tile.scatter_add_(1, (y.clamp(max=2) * N_BINS + bins).flatten(1), (y != NO_DATA).float().flatten(1))
        counts.index_add_(0, code[i:i + 128] * 2 + kept, tile.double())
    return names, counts.cpu().numpy().reshape(len(names), 2, 3, N_BINS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=["unet", "floodvit"])
    parser.add_argument("--tiles", type=Path, default=Path("data/tiles"), help="output of prepare.py")
    parser.add_argument("--out", type=Path, default=Path("data/histograms"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, help="fewer steps, for a quick test")
    parser.add_argument("--kurosiwo", type=Path, help="clone of github.com/Orion-AI-Lab/KuroSiwo (FloodViT only)")
    parser.add_argument("--weights", type=Path, help="FloodViT weights linked in that repository")
    args = parser.parse_args()

    encoder = None
    if args.model == "floodvit":
        if not (args.kurosiwo and args.weights):
            parser.error("floodvit needs --kurosiwo and --weights")
        sys.path.insert(0, str(args.kurosiwo))
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
        encoder = checkpoint.model.to(DEVICE).eval().requires_grad_(False)

    tiles = pd.read_csv(args.tiles / "train.csv")
    x = load_to_gpu(np.load(args.tiles / "train_x.npy", mmap_mode="r"), encoder)
    y = torch.from_numpy(np.load(args.tiles / "train_y.npy")).to(DEVICE)
    test_x, test_y, test = load_test(args.tiles)
    steps = args.steps or math.ceil(TILES_SHOWN / BATCH[args.model])
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for run in args.runs:
            index, own, target = run_settings(run, tiles)
            dry_weight = own / (1 - own) / (target / (1 - target))
            print(f"{args.model} {run} seed {seed}: {len(index)} tiles, training prevalence {target:.4f}", flush=True)
            model = train(args.model, seed, x, y, index, dry_weight, steps)
            torch.save(model.state_dict(), args.checkpoints / f"{args.model}_{run}_seed{seed}.pt")
            events, counts = score_histograms(model, encoder, test_x, test_y, test.event)
            save_histograms(args.out, args.model, run, seed, events, counts)


if __name__ == "__main__":
    main()
