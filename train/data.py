"""Data for the standardized stage-1 distillation: 4-view windows of rectified (pinhole), upright, 700x700 ASE frames.

One dataset item = one scene window = 4 frames of one scene (see train/make_manifest.py for how the windows were drawn), returned as
  images  [4, 3, 700, 700]  float32, ImageNet-normalized (DA3's normalization), upright, pinhole
  scene   int               scene id
  frames  [4]               frame numbers (vignette<frame>.jpg)
so a batch of one scene is [B, 4, 3, 700, 700], the layout DA3's backbone takes (B, views, ...).

Geometry: the 704x704 fisheye frame is resampled straight onto a 700x700 pinhole grid (so "scale to 700, not cropped" and "undistort" are one
resampling), with Aria's own ASE camera model (projectaria_tools.projects.ase.get_ase_rgb_calibration). The pinhole focal is the fisheye's
native focal scaled by 700/704, i.e. ~296 px = a 100 degree field of view, centered. Pixels outside the fisheye's valid area are black.
The frames are stored sideways, so the output is rotated 90 degrees clockwise to be upright (as DA3 expects).
The mapping is cached in train/calibration/ase_pinhole_700.npz, so projectaria_tools is only needed to (re)build it:
  python -m train.data --build-calibration
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DEFAULT_MANIFEST = HERE / "manifests" / "ase_stage1_seed0.json"


def calibration_path(size: int) -> Path:
    return HERE / "calibration" / f"ase_pinhole_{size}.npz"


class FisheyeToPinhole:
    """Sampling grid from a size x size pinhole image back into the ASE fisheye frame."""

    def __init__(self, size: int = 700):
        self.size = size
        path = calibration_path(size)
        if path.exists():
            d = np.load(path)
            self.grid, self.valid, self.focal, self.src = torch.from_numpy(d["grid"]), torch.from_numpy(d["valid"]), float(d["focal"]), int(d["src"])
        else:
            self.grid, self.valid, self.focal, self.src = self._compute(size)
            self.save(path)
        self.grid = self.grid[None]                                           # [1, size, size, 2] for grid_sample

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, grid=self.grid.numpy() if self.grid.ndim == 3 else self.grid[0].numpy(), valid=self.valid.numpy(),
                            focal=np.array(self.focal), src=np.array(self.src))

    @staticmethod
    def _compute(size: int):
        from projectaria_tools.projects.ase import get_ase_rgb_calibration
        calib = get_ase_rgb_calibration()
        src_w, src_h = (int(v) for v in calib.get_image_size())
        assert src_w == src_h, "square fisheye frames expected"
        focal = float(np.ravel(calib.get_focal_lengths())[0]) * size / src_w   # native scale, adjusted to the output size
        coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) / focal
        grid = np.full((size, size, 2), 2.0, dtype=np.float32)                  # 2.0 = outside [-1,1] -> grid_sample gives zeros
        valid = np.zeros((size, size), dtype=bool)
        t0 = time.time()
        for r, y in enumerate(coords):
            for c, x in enumerate(coords):
                p = calib.project(np.array([x, y, 1.0]))
                if p is None:
                    continue
                u, v = float(p[0]), float(p[1])
                if 0 <= u <= src_w - 1 and 0 <= v <= src_h - 1:
                    grid[r, c] = (2.0 * u / (src_w - 1) - 1.0, 2.0 * v / (src_h - 1) - 1.0)   # pixel centers <-> align_corners=True
                    valid[r, c] = True
            if r % 100 == 0:
                print(f"  calibration row {r}/{size}  {time.time() - t0:.0f}s", flush=True)
        assert valid.any(), "no output pixel maps into the fisheye image"
        return torch.from_numpy(grid), torch.from_numpy(valid), focal, src_w

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """[3, src, src] float in [0,1] -> [3, size, size] pinhole, zeros outside the valid area."""
        return F.grid_sample(img[None], self.grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]


class ASEWindows(Dataset):
    """4-view windows from a manifest split ('train' or 'val'). flip: random horizontal flip, the same for all 4 views of a sample."""

    def __init__(self, split: str, manifest: Path = DEFAULT_MANIFEST, root: Path | None = None, size: int = 700, flip: bool = False):
        m = json.load(open(manifest))
        self.root, self.size, self.flip = Path(root or m["root_hint"]), size, flip
        self.items = [(int(s), w) for s in m[split] for w in m["windows"][str(s)]]
        self.to_pinhole = FisheyeToPinhole(size)

    def __len__(self):
        return len(self.items)

    def load_frame(self, scene: int, frame: int, rectify: bool = True) -> torch.Tensor:
        img = Image.open(self.root / str(scene) / "rgb" / f"vignette{frame:07d}.jpg").convert("RGB")
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        if not rectify:
            return x
        return torch.rot90(self.to_pinhole(x), k=-1, dims=(1, 2))              # clockwise 90 deg -> upright

    def __getitem__(self, i: int):
        scene, frames = self.items[i]
        x = torch.stack([self.load_frame(scene, f) for f in frames])           # [4, 3, size, size] in [0,1]
        if self.flip and torch.rand(()) < 0.5:
            x = x.flip(-1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return dict(images=x, scene=scene, frames=torch.tensor(frames))


class EpochSampler(torch.utils.data.Sampler):
    """The sample order of one epoch, reproducible from (seed, epoch); `start` skips samples already used (resuming mid-epoch)."""

    def __init__(self, n: int, epoch: int, seed: int = 0, shuffle: bool = True, start: int = 0):
        self.n, self.epoch, self.seed, self.shuffle, self.start = n, epoch, seed, shuffle, start

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed * 1000 + self.epoch))
        else:
            order = torch.arange(self.n)
        return iter(order[self.start:].tolist())

    def __len__(self):
        return max(0, self.n - self.start)


def make_loader(ds: ASEWindows, batch_size: int = 1, epoch: int = 0, seed: int = 0, shuffle: bool = True, workers: int = 4, start: int = 0) -> DataLoader:
    """A fresh shuffled order for every epoch (reproducible from seed + epoch); start = samples to skip when resuming mid-epoch."""
    return DataLoader(ds, batch_size=batch_size, sampler=EpochSampler(len(ds), epoch, seed, shuffle, start), num_workers=workers,
                      drop_last=shuffle, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-calibration", action="store_true")
    ap.add_argument("--size", type=int, default=700)
    a = ap.parse_args()
    if a.build_calibration:
        p = calibration_path(a.size)
        p.unlink(missing_ok=True)
        t = time.time()
        cam = FisheyeToPinhole(a.size)
        print(f"built {p} in {time.time() - t:.0f}s: focal {cam.focal:.1f}px, valid {cam.valid.float().mean():.3f} of the output")
