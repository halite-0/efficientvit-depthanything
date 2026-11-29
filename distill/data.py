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
    """item = (frame_index, bucket_index) -> normalized float tensor (3,H,W), H/W multiples of 14, never upsampled.

    views > 1: item -> (views,3,H,W), the anchor frame plus views-1 other frames of the SAME scene taken from
    +-`window` positions in the (stride-subsampled) file list, i.e. overlapping but with real parallax.
    All views of a sample share the same flip.
    """

    def __init__(self, files: list[str], buckets: list[str], train: bool = True, views: int = 1, window: int = 3):
        self.files, self.train, self.views, self.window = files, train, views, window
        self.specs = [parse_bucket(b) for b in buckets]
        scene = [Path(f).parent.parent.name for f in files]
        self.lo, self.hi = [0] * len(files), [0] * len(files)  # [lo,hi) = this file's scene in the list
        i = 0
        while i < len(files):
            j = i
            while j < len(files) and scene[j] == scene[i]:
                j += 1
            for k in range(i, j):
                self.lo[k], self.hi[k] = i, j
            i = j

    def __len__(self):
        return len(self.files)

    def _view_indices(self, idx: int) -> list[int]:
        cand = [j for j in range(max(self.lo[idx], idx - self.window), min(self.hi[idx], idx + self.window + 1)) if j != idx]
        n = self.views - 1
        if not cand:
            others = [idx] * n
        elif len(cand) >= n:
            others = random.sample(cand, n) if self.train else sorted(cand, key=lambda j: (abs(j - idx), j))[:n]
        else:
            others = cand + (random.choices(cand, k=n - len(cand)) if self.train else [cand[0]] * (n - len(cand)))
        return [idx] + sorted(others)

    def __getitem__(self, item):
        idx, b = item
        flip = self.train and random.random() < 0.5
        if self.views == 1:
            return self._load(idx, b, flip)
        return torch.stack([self._load(j, b, flip) for j in self._view_indices(idx)])

    def _load(self, idx, b, flip):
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
        if flip:
            x = x.flip(-1)
        return (x - IMAGENET_MEAN) / IMAGENET_STD


class BucketBatchSampler(Sampler):
    """Yields lists of (frame_idx, bucket_idx). One bucket per batch; batch size = tokens_per_batch // tokens(bucket).

    Deterministic given (seed, start_step) so training can resume mid-epoch.
    """

    def __init__(self, n: int, buckets: list[str], native_hw: tuple[int, int], tokens_per_batch: int,
                 seed: int = 0, start_step: int = 0, max_bs: int = 256, views: int = 1):
        self.n, self.seed, self.start_step = n, seed, start_step
        from .sizing import fit_size
        self.shapes = []  # the actual (H, W) each bucket resolves to for this dataset
        for (hw, mode) in (parse_bucket(b) for b in buckets):
            self.shapes.append(fit_size(*native_hw) if mode == "max" else resolve_bucket(hw, native_hw))
        # a sample holds `views` images, so batch size (samples) shrinks to keep tokens/step ~constant
        self.views = views
        self.bucket_bs = [max(1, min(max_bs, tokens_per_batch // (views * tokens(s)))) for s in self.shapes]

    @property
    def mean_images_per_step(self) -> float:
        return self.views * sum(self.bucket_bs) / len(self.bucket_bs)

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
