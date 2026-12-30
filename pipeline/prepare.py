"""Turn the Kuro Siwo GRD webdataset into one array per partition.

Writes to --out, for train (27 floods) and test (all held-out floods of the benchmark):
  <partition>_x.npy  (tiles, 6, 224, 224) float16, linear backscatter: VV, VH after the flood, then of both earlier images
  <partition>_y.npy  (tiles, 224, 224) uint8: 0 dry, 1 permanent water, 2 flood, 3 no data
  <partition>.csv    event, tile id and pixels per class

Usage: python pipeline/prepare.py --shards KURO_SIWO/GRD --out data/tiles
"""
import argparse
import io
import json
import tarfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import BENCHMARK_TEST, BENCHMARK_VALIDATION

BANDS = ["flood_vv", "flood_vh", "sec1_vv", "sec1_vh", "sec2_vv", "sec2_vh"]


def group_of(event):
    return "validation" if event in BENCHMARK_VALIDATION else "test" if event in BENCHMARK_TEST else "train"


def read_tiles(shard, with_images):
    """Yield (info, mask, images or None) for every tile of a shard that has all six images."""
    def finish(files, names):
        if names >= {f"{b}.npy" for b in BANDS} | {"info.json", "mask.npy"}:
            images = np.stack([np.load(io.BytesIO(files[f"{b}.npy"]))[0] for b in BANDS]) if with_images else None
            yield json.loads(files["info.json"]), np.load(io.BytesIO(files["mask.npy"]))[0], images

    wanted = {"info.json", "mask.npy"} | ({f"{b}.npy" for b in BANDS} if with_images else set())
    key, files, names = None, {}, set()
    with tarfile.open(shard) as tar:
        for member in tar:
            k, name = member.name.split(".", 1)
            if k != key:
                yield from finish(files, names)
                key, files, names = k, {}, set()
            names.add(name)
            if name in wanted:
                files[name] = tar.extractfile(member).read()
    yield from finish(files, names)


def list_tiles(shard):
    rows = []
    for info, mask, _ in read_tiles(shard, with_images=False):
        event = int(info["actid"])
        date = str(info.get("flood_date", ""))[:10].replace("-", "")
        pixels = np.bincount(mask.astype(int).ravel(), minlength=4)[:4]
        rows.append((group_of(event), event, f"{info['aoiid']}_{info['grid_id']}_{date}", *pixels))
    return rows


def write_tiles(job, out):
    """Copy the tiles of one shard into the arrays, starting at the given row of each group."""
    shard, row = job
    arrays = {p: [np.load(out / f"{p}_{a}.npy", mmap_mode="r+") for a in "xy"] for p in ("train", "test")}
    for info, mask, images in read_tiles(shard, with_images=True):
        group = group_of(int(info["actid"]))
        x, y = arrays["train" if group == "train" else "test"]
        x[row[group]], y[row[group]] = images, mask
        row[group] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", type=Path, required=True, help="folder with shard-*.tar")
    parser.add_argument("--out", type=Path, default=Path("data/tiles"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shards = sorted(args.shards.glob("shard-*.tar"))
    groups = ("train", "validation", "test")  # the test array holds the validation events first
    with Pool(min(args.workers, len(shards))) as pool:
        rows = pool.map(list_tiles, shards, chunksize=1)
        count = {g: [sum(r[0] == g for r in shard) for shard in rows] for g in groups}
        table = pd.DataFrame([r for g in groups for shard in rows for r in shard if r[0] == g],
                             columns=["group", "event", "tile", "dry", "permanent", "flood", "nodata"])
        for partition in ("train", "test"):
            part = table[(table.group == "train") == (partition == "train")].drop(columns="group")
            part.to_csv(args.out / f"{partition}.csv", index=False)
            for name, kind, shape in (("x", np.float16, (6, 224, 224)), ("y", np.uint8, (224, 224))):
                np.lib.format.open_memmap(args.out / f"{partition}_{name}.npy", "w+", kind, (len(part), *shape))
        first = {g: np.cumsum([0] + count[g][:-1]) for g in groups}
        first["test"] = first["test"] + sum(count["validation"])
        jobs = [(shard, {g: int(first[g][i]) for g in groups}) for i, shard in enumerate(shards)]
        pool.map(partial(write_tiles, out=args.out), jobs, chunksize=1)
    print({g: sum(count[g]) for g in groups})


if __name__ == "__main__":
    main()
