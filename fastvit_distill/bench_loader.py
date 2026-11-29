#!/usr/bin/env python3
"""
Measure how many images per second ASEDataset can load.

Each worker count uses different images, so no test reuses files that an
earlier one loaded. Files read before this script may still be cached, so run
it before scan_ase.py. No GPU is needed.

    python bench_loader.py --root ~/TinyML/data/ase_raw --workers 2 4 8
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ase_dataset import ASEDataset


def batch_counts(workers: int, min_batches: int) -> tuple[int, int]:
    """
    Return the number of warmup batches and timed batches.

    Workers tend to finish batches in groups. We skip the first group, which
    includes startup time, then time at least two full groups.
    """
    groups = max(2, math.ceil(min_batches / workers))
    return workers, groups * workers


def measure(dataset, indices: list[int], batch_size: int, workers: int,
            warmup: int) -> float:
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        num_workers=workers)
    images, start = 0, 0.0
    for step, batch in enumerate(loader, start=1):
        if step == warmup:
            start = time.perf_counter()
        elif step > warmup:
            images += batch["image"].shape[0]
    return images / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--min-batches", type=int, default=10,
                        help="minimum number of timed batches per worker count")
    parser.add_argument("--with-depth", action="store_true",
                        help="also load ground-truth depth, as in evaluation")
    args = parser.parse_args()
    if min(args.batch_size, args.min_batches, *args.workers) < 1:
        parser.error("batch size, batch count and worker counts must be at least 1")

    # training uses the teacher's outputs, so it doesn't need ground-truth depth.
    dataset = ASEDataset(args.root.expanduser(), split="train",
                         load_depth=args.with_depth)
    # on Linux, this respects the CPU limit set by Slurm.
    cpus = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else os.cpu_count())
    print(f"train frames: {len(dataset)}  batch size: {args.batch_size}  "
          f"full batches per epoch: {len(dataset) // args.batch_size}")
    print(f"available CPUs: {cpus}  ground-truth depth: {args.with_depth}", flush=True)

    plan = [(workers, *batch_counts(workers, args.min_batches)) for workers in args.workers]
    needed = sum((warmup + timed) * args.batch_size for _, warmup, timed in plan)
    if needed > len(dataset):
        raise SystemExit(f"FATAL: this test needs {needed} images, but there are only "
                         f"{len(dataset)}. Use fewer workers or batches.")

    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0)).tolist()
    offset = 0
    for workers, warmup, timed in plan:
        count = (warmup + timed) * args.batch_size
        rate = measure(dataset, order[offset:offset + count], args.batch_size,
                       workers, warmup)
        offset += count
        note = "  (more workers than CPUs)" if cpus and workers > cpus else ""
        print(f"workers={workers:>2}: {rate:6.1f} images/s, "
              f"{args.batch_size / rate:5.2f}s per batch, "
              f"{len(dataset) / rate / 60:5.1f} min per epoch{note}", flush=True)
    print("\nLoader benchmark finished.")


if __name__ == "__main__":
    main()
