"""ASE (Aria Synthetic Environments) frames + a token-budget bucket sampler.

Layout (verified on the server): <root>/<scene>/rgb/vignetteNNNNNNN.jpg, scenes are
numeric folder names 0..99 (the root also holds a non-scene .json file; ignored).
Only RGB is needed for stage-1 feature distillation.

Buckets (see sizing.py): each batch uses ONE shape; batch size is chosen so that
tokens/step stays ~constant (DA3 paper sec 3.4). Shapes never exceed the native frame.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .sizing import PATCH, parse_bucket, resolve_bucket, tokens

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def list_frames(root: Path, stride: int = 10, max_images: int | None = None,
                rgb_glob: str = "rgb/*.jpg", scenes: list[str] | None = None) -> list[str]:
    """Every `stride`-th frame of every numeric scene folder (consecutive frames are near-duplicates)."""
    root = Path(root)
    names = scenes or sorted((p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    out: list[str] = []
    for s in names:
        files = sorted((root / s).glob(rgb_glob))
        out += [str(f) for f in files[::stride]]
    if max_images and len(out) > max_images:
        idx = np.linspace(0, len(out) - 1, max_images).round().astype(int)
        out = [out[i] for i in idx]
    if not out:
        raise FileNotFoundError(f"no frames under {root} (glob {rgb_glob})")
    return out


class FrameDataset(Dataset):
    """item = (frame_index, bucket_index) -> normalized float tensor (3,H,W), H/W multiples of 14, never upsampled."""

    def __init__(self, files: list[str], buckets: list[str], train: bool = True):
        self.files, self.train = files, train
        self.specs = [parse_bucket(b) for b in buckets]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, item):
        idx, b = item
        img = Image.open(self.files[idx]).convert("RGB")
        w0, h0 = img.size
        (bh, bw), mode = self.specs[b]
        if mode == "max":
            from .sizing import fit_size
            th, tw = fit_size(h0, w0)
            mode = "crop"
        else:
            th, tw = resolve_bucket((bh, bw), (h0, w0))
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        if mode == "crop":
            # native-scale crop: no resampling at all
            top = random.randint(0, h0 - th) if self.train else (h0 - th) // 2
            left = random.randint(0, w0 - tw) if self.train else (w0 - tw) // 2
            x = x[:, top:top + th, left:left + tw]
        elif (th, tw) != (h0, w0):
            # resize (never an upscale: th<=h0 and tw<=w0 by construction)
            x = F.interpolate(x[None], size=(th, tw), mode="bilinear", antialias=True, align_corners=False)[0]
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
        return (x - IMAGENET_MEAN) / IMAGENET_STD


class BucketBatchSampler(Sampler):
    """Yields lists of (frame_idx, bucket_idx). One bucket per batch; batch size = tokens_per_batch // tokens(bucket).

    Deterministic given (seed, start_step) so training can resume mid-epoch.
    """

    def __init__(self, n: int, buckets: list[str], native_hw: tuple[int, int], tokens_per_batch: int,
                 seed: int = 0, start_step: int = 0, max_bs: int = 256):
        self.n, self.seed, self.start_step = n, seed, start_step
        from .sizing import fit_size
        self.shapes = []  # the actual (H, W) each bucket resolves to for this dataset
        for (hw, mode) in (parse_bucket(b) for b in buckets):
            self.shapes.append(fit_size(*native_hw) if mode == "max" else resolve_bucket(hw, native_hw))
        self.bucket_bs = [max(1, min(max_bs, tokens_per_batch // tokens(s))) for s in self.shapes]

    def __iter__(self):
        rng = random.Random(self.seed)
        step = 0
        order: list[int] = []
        while True:
            b = rng.randrange(len(self.bucket_bs))
            bs = self.bucket_bs[b]
            if len(order) < bs:
                perm = list(range(self.n)); rng.shuffle(perm); order += perm
            batch, order = order[:bs], order[bs:]
            if step >= self.start_step:
                yield [(i, b) for i in batch]
            step += 1

    def __len__(self):  # infinite stream; the training loop counts steps
        return 2**31 - 1
