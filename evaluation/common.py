"""
Shared pieces of the team evaluation: the test set, its ground truth, models and metrics.

Test set: ASE scenes 400-409, the first 20 frames of each (200 images), in the
same geometry as training (train/data.py): the 704x704 fisheye frame resampled
onto a 700x700 upright pinhole camera (focal ~295.9 px) and ImageNet-normalized.
Ground truth uses the same sampling grid (nearest neighbor), is converted from
ASE's distance along the ray to z-depth (z = r / ||K^-1 [u, v, 1]||) and to
meters. Depth values 0 and 65535 and pixels outside the fisheye image are
invalid.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train.data import IMAGENET_MEAN, IMAGENET_STD, FisheyeToPinhole

TEST_SCENES = list(range(400, 410))
FRAMES_PER_SCENE = 20
INVALID_DEPTH_MM = (0, 65535)
MIN_VALID_PIXELS = 100
COMPARISONS = ("student_vs_gt", "teacher_vs_gt", "student_vs_teacher")
METRICS = ("absrel", "rmse", "delta1")


def parse_scenes(text: str) -> list[int]:
    """
    Turn "400-409" or "400,402,405" into a sorted list of scene IDs.
    """
    scenes = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        scenes.update(range(int(low), int(high or low) + 1))
    return sorted(scenes)


def upright(x: torch.Tensor) -> torch.Tensor:
    # ASE frames are stored sideways; rotating 90 degrees clockwise matches train/data.py.
    return torch.rot90(x, k=-1, dims=(-2, -1)).contiguous()


class TestSet:
    """
    The first frames_per_scene frames of each test scene, rectified like the training data.
    """

    def __init__(self, root: Path, scenes: list[int] = TEST_SCENES,
                 frames_per_scene: int = FRAMES_PER_SCENE, size: int = 700):
        self.root, self.size = Path(root), size
        self.camera = FisheyeToPinhole(size)
        # ||K^-1 [u, v, 1]|| for every pinhole pixel, before rotation (same pixel
        # coordinates as the calibration grid).
        coords = (torch.arange(size, dtype=torch.float64) - (size - 1) / 2.0) / self.camera.focal
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        self.ray_norm = torch.sqrt(x ** 2 + y ** 2 + 1.0).float()
        self.inside = upright(self.camera.valid.bool())
        self.frames: dict[int, list[int]] = {}
        for scene in scenes:
            files = sorted((self.root / str(scene) / "rgb").glob("vignette*.jpg"))
            ids = [int(f.stem[len("vignette"):]) for f in files][:frames_per_scene]
            if len(ids) < frames_per_scene:
                raise SystemExit(f"FATAL: scene {scene} in {self.root} has {len(ids)} frames, "
                                 f"{frames_per_scene} are needed")
            self.frames[scene] = ids

    def __len__(self) -> int:
        return sum(len(f) for f in self.frames.values())

    def image(self, scene: int, frame: int) -> torch.Tensor:
        """
        Normalized RGB [3, size, size], exactly as train/data.py makes it.
        """
        path = self.root / str(scene) / "rgb" / f"vignette{frame:07d}.jpg"
        with Image.open(path) as img:
            x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.uint8).copy())
        x = x.permute(2, 0, 1).float() / 255.0
        return (upright(self.camera(x)) - IMAGENET_MEAN) / IMAGENET_STD

    def depth(self, scene: int, frame: int) -> torch.Tensor:
        """
        Ground-truth z-depth in meters [size, size]; 0 = invalid.
        """
        path = self.root / str(scene) / "depth" / f"depth{frame:07d}.png"
        with Image.open(path) as img:
            raw = torch.from_numpy(np.asarray(img, dtype=np.float32).copy())
        if raw.shape[-1] != self.camera.src:
            raise SystemExit(f"FATAL: {path} is {tuple(raw.shape)}, expected {self.camera.src} wide")
        for value in INVALID_DEPTH_MM:
            raw[raw == value] = 0.0
        # nearest neighbor so depth is never averaged across object edges.
        ray = F.grid_sample(raw[None, None], self.camera.grid, mode="nearest",
                            padding_mode="zeros", align_corners=True)[0, 0]
        z = ray / 1000.0 / self.ray_norm
        return upright(z)

    def scene_frames(self, scene: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        All test frames of one scene: images [F, 3, H, W] and depth [F, H, W].
        """
        frames = self.frames[scene]
        return (torch.stack([self.image(scene, f) for f in frames]),
                torch.stack([self.depth(scene, f) for f in frames]))


def view_groups(num_frames: int, views: int) -> list[tuple[int, list[bool]]]:
    """
    Split a scene's frames into groups of `views` consecutive frames.

    Returns (first frame index, which views to score) per group. When `views`
    doesn't divide the frame count, the last group is the last `views` frames
    and only its frames not scored yet count, so every view count scores every
    test image exactly once.
    """
    if views > num_frames:
        raise ValueError(f"{views} views needs at least {views} frames per scene")
    groups, next_unscored = [], 0
    while next_unscored < num_frames:
        start = min(next_unscored, num_frames - views)
        groups.append((start, [start + i >= next_unscored for i in range(views)]))
        next_unscored = start + views
    return groups


def depth_metrics(pred: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> dict | None:
    """
    Median-scale pred to ref on the mask, then AbsRel, RMSE (ref's units) and delta1.

    Also returns the median scale factor applied to pred. Returns None if fewer
    than MIN_VALID_PIXELS pixels are valid.
    """
    mask = mask & (ref > 0) & (pred > 0) & torch.isfinite(pred)
    if int(mask.sum()) < MIN_VALID_PIXELS:
        return None
    p, r = pred[mask].double(), ref[mask].double()
    scale = r.median() / p.median()
    p = p * scale
    return {"scale": scale.item(),
            "absrel": ((p - r).abs() / r).mean().item(),
            "rmse": ((p - r) ** 2).mean().sqrt().item(),
            "delta1": (torch.maximum(p / r, r / p) < 1.25).double().mean().item()}


def summarize(rows: list[dict], comparison: str, boot: int = 1000, seed: int = 0) -> dict | None:
    """
    Mean of each metric over images, with a 95% interval from resampling scenes.
    """
    rows = [r for r in rows if r.get(f"{comparison}_absrel") is not None]
    if not rows:
        return None
    by_scene: dict[int, list[dict]] = {}
    for r in rows:
        by_scene.setdefault(r["scene"], []).append(r)
    scenes = sorted(by_scene)
    rng = np.random.default_rng(seed)
    out = {"n_images": len(rows), "n_scenes": len(scenes)}
    for m in METRICS:
        key = f"{comparison}_{m}"
        out[m] = float(np.mean([r[key] for r in rows]))
        sums = np.array([sum(r[key] for r in by_scene[s]) for s in scenes])
        counts = np.array([len(by_scene[s]) for s in scenes])
        picks = rng.integers(0, len(scenes), size=(boot, len(scenes)))
        means = sums[picks].sum(1) / counts[picks].sum(1)
        out[f"{m}_ci95"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out


def load_models(ckpt: Path | None, teacher_id: str, device: torch.device):
    """
    Load the frozen DA3 teacher and, if ckpt is given, the fused student from train.py's checkpoint.
    """
    from train.adapter.student import load_student_checkpoint
    from train.teacher import load_teacher

    net = load_teacher(teacher_id, device)
    student, info = None, {}
    if ckpt is not None:
        student, saved = load_student_checkpoint(str(ckpt))
        # fuses RepViT / FastViT branches; outputs are unchanged and inference is faster.
        student = student.eval().reparameterize().to(device)
        for p in student.parameters():
            p.requires_grad_(False)
        cfg = saved.get("student_config", {})
        info = {"checkpoint": str(ckpt), "step": saved.get("step"), "trunk": cfg.get("trunk"),
                "trunk_res": cfg.get("encoder_res"),
                "params_m": {k: round(v / 1e6, 2) for k, v in student.param_counts().items()}}
    return net, student, info


def upsert_csv(path: Path, rows: list[dict], key: tuple[str, ...]) -> None:
    """
    Add rows to a shared CSV that every teammate writes to.

    Existing rows with the same key values (such as the same model and view
    count) are replaced, so rerunning a model updates its rows instead of
    duplicating them. New columns are added at the end.
    """
    path = Path(path).expanduser()
    old: list[dict] = []
    if path.exists():
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))
    new_keys = {tuple(str(r.get(k, "")) for k in key) for r in rows}
    kept = [r for r in old if tuple(r.get(k, "") for k in key) not in new_keys]
    columns = list(dict.fromkeys([c for r in old for c in r] + [c for r in rows for c in r]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept + rows)
    print(f"updated {path}: {len(rows)} rows for this run, {len(kept) + len(rows)} in total")


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        import platform
        return platform.processor() or "unknown CPU"
