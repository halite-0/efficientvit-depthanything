"""
Single-view Aria Synthetic Environments (ASE) dataset for distillation.

Expected layout (anything else in a scene folder is ignored):
    <root>/<scene_id>/rgb/vignette0000000.jpg
    <root>/<scene_id>/depth/<name ending in frame number>.png

Raw ASE images are fisheye, and raw depth is the distance along each pixel's
ray in millimeters. This loader resamples RGB and depth to one shared pinhole
camera, converts depth to z-depth in meters, and rotates both upright.

Each image is returned as [3, H, W], so a batch is [B, 3, H, W]. To give DA3
independent single-view inputs, use batch["image"].unsqueeze(1), which is
[B, 1, 3, H, W]. [1, B, 3, H, W] would make DA3 attend across the images.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

PATCH_SIZE = 14  # DA3 patch size
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # same normalization as DA3
IMAGENET_STD = (0.229, 0.224, 0.225)

# assumed to mean "no depth"; check_ase.py reports how often each one occurs.
INVALID_DEPTH_MM = (0, 65535)

SPLITS = ("train", "val", "test")
MAX_FRAMES_PER_SCENE = 100
# "even" spreads the chosen frames over each video. "first" takes the first
# ones, which is what the team uses for the shared test scenes 400-409.
FRAME_SELECTIONS = ("even", "first")

# make_calibration.py saves its files here, next to this script.
CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"


def calibration_path(size: int, focal: float | None = None) -> Path:
    """
    Return where the saved camera mapping for these settings belongs.
    """
    name = "native" if focal is None else str(float(focal))
    return CALIBRATION_DIR / f"ase_pinhole_{size}_{name}.npz"


def scene_split(scene_id: int) -> str:
    """
    Assign whole scenes 80/10/10, so frames from one scene never cross splits.

    The rule depends only on the scene ID, so assignments don't change when
    more scenes are downloaded, and teammates get the same split.
    """
    return {8: "val", 9: "test"}.get(scene_id % 10, "train")


def list_scenes(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"ASE root not found: {root}")
    scenes = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(scenes, key=lambda p: int(p.name))


def index_frames(folder: Path, suffixes: tuple[str, ...]) -> dict[int, Path]:
    """
    Map the number at the end of each filename to its path.
    """
    frames: dict[int, Path] = {}
    if not folder.is_dir():
        return frames
    for path in sorted(folder.iterdir()):
        match = re.search(r"(\d+)$", path.stem)
        if path.suffix.lower() not in suffixes or match is None:
            continue
        frame_id = int(match.group(1))
        if frame_id in frames:
            raise ValueError(f"Duplicate frame {frame_id}: {frames[frame_id]} and {path}")
        frames[frame_id] = path
    return frames


def rgb_frames(scene: Path) -> dict[int, Path]:
    return index_frames(scene / "rgb", (".jpg", ".jpeg", ".png"))


def depth_frames(scene: Path) -> dict[int, Path]:
    return index_frames(scene / "depth", (".png",))


def select_frames(frame_ids, max_frames: int | None = MAX_FRAMES_PER_SCENE,
                  selection: str = "even") -> list[int]:
    """
    Choose up to max_frames frame IDs (None keeps them all).

    There's no randomness, so everyone gets the same frames. With "even", each
    chosen frame is the middle of one of max_frames equal parts of the video.
    With "first", they're the lowest frame IDs.
    """
    if selection not in FRAME_SELECTIONS:
        raise ValueError(f"selection must be one of {FRAME_SELECTIONS}, got {selection!r}")
    frame_ids = sorted(frame_ids)
    n = len(frame_ids)
    if max_frames is None or n <= max_frames:
        return frame_ids
    if selection == "first":
        return frame_ids[:max_frames]
    return [frame_ids[(2 * i + 1) * n // (2 * max_frames)] for i in range(max_frames)]


def load_rgb(path: Path) -> torch.Tensor:
    """
    Return RGB as float32 [3, H, W] in [0, 1].
    """
    with Image.open(path) as img:
        array = np.array(img.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1) / 255.0


def load_depth_mm(path: Path) -> np.ndarray:
    """
    Return the stored depth values (ray distance in mm) as [H, W].
    """
    with Image.open(path) as img:
        array = np.array(img)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"Expected single-channel integer depth in {path}, "
                         f"got shape {array.shape}, dtype {array.dtype}")
    return array


class FisheyeToPinhole:
    """
    Resample ASE fisheye images to a centered square pinhole camera.

    The mapping comes from a file saved by make_calibration.py, if there is one
    for these settings. Otherwise, it's calculated with projectaria_tools. That
    package can't be installed alongside DA3, so the DA3 environment needs the
    saved file. Each image then needs only one grid_sample call.
    """

    def __init__(self, size: int, focal: float | None = None, use_saved: bool = True):
        path = calibration_path(size, focal)
        if use_saved and path.is_file():
            with np.load(path) as data:
                self.src_w, self.src_h = (int(v) for v in data["src_size"])
                self.focal = float(data["focal"])
                self.size = size
                grid, valid = data["grid"], data["valid"]
        else:
            grid, valid = self._compute(size, focal)

        # a point at ray distance d has z = d / ||(x, y, 1)||.
        coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) / self.focal
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        ray_to_z = 1.0 / np.sqrt(xx**2 + yy**2 + 1.0)

        self.grid = torch.from_numpy(grid)
        self.valid = torch.from_numpy(valid)
        self.ray_to_z = torch.from_numpy(ray_to_z.astype(np.float32))

    def save(self, path: Path) -> None:
        """
        Save the mapping so it can be used without projectaria_tools.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, src_size=np.array([self.src_w, self.src_h]),
                            focal=np.array(self.focal, dtype=np.float64),
                            grid=self.grid.numpy(), valid=self.valid.numpy())

    def _compute(self, size: int, focal: float | None) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate the sampling grid and valid mask from Aria's camera model.
        """
        try:
            from projectaria_tools.projects.ase import get_ase_rgb_calibration
        except ImportError as exc:
            raise ImportError(
                f"There's no saved camera mapping at {calibration_path(size, focal)}, and "
                "projectaria_tools couldn't be imported. Run make_calibration.py in the "
                "Aria environment with the same size and focal length.") from exc

        calib = get_ase_rgb_calibration()
        self.src_w, self.src_h = (int(v) for v in calib.get_image_size())
        if focal is None:
            # keep the fisheye image's central scale, adjusted for output size.
            native_focal = float(np.ravel(calib.get_focal_lengths())[0])
            focal = native_focal * size / self.src_w
        self.size = size
        self.focal = float(focal)

        # integer coordinates are pixel centers, which matches
        # align_corners=True in grid_sample below.
        center = (size - 1) / 2.0
        coords = (np.arange(size, dtype=np.float64) - center) / self.focal

        source = np.full((size, size, 2), -1.0, dtype=np.float64)
        valid = np.zeros((size, size), dtype=bool)
        for row, y in enumerate(coords):
            for col, x in enumerate(coords):
                pixel = calib.project(np.array([x, y, 1.0]))
                if pixel is None:  # outside the camera's valid area
                    continue
                u, v = float(pixel[0]), float(pixel[1])
                if 0 <= u <= self.src_w - 1 and 0 <= v <= self.src_h - 1:
                    source[row, col] = (u, v)
                    valid[row, col] = True
        if not valid.any():
            raise RuntimeError("No output pixel maps into the fisheye image; "
                               "check the calibration and focal length.")

        grid = np.empty_like(source)
        grid[..., 0] = 2.0 * source[..., 0] / (self.src_w - 1) - 1.0
        grid[..., 1] = 2.0 * source[..., 1] / (self.src_h - 1) - 1.0
        grid[~valid] = 2.0  # outside [-1, 1], so grid_sample returns zero
        return grid.astype(np.float32), valid

    def intrinsics(self) -> torch.Tensor:
        # the camera is square and centered, so a 90-degree image rotation
        # leaves this matrix unchanged.
        c = (self.size - 1) / 2.0
        return torch.tensor([[self.focal, 0.0, c], [0.0, self.focal, c], [0.0, 0.0, 1.0]])

    def _sample(self, image: torch.Tensor, mode: str) -> torch.Tensor:
        if tuple(image.shape[-2:]) != (self.src_h, self.src_w):
            raise ValueError(f"Image is {tuple(image.shape[-2:])} (H, W), but the "
                             f"calibration expects {(self.src_h, self.src_w)}")
        return F.grid_sample(image[None], self.grid[None], mode=mode,
                             padding_mode="zeros", align_corners=True)[0]

    def rgb(self, image: torch.Tensor) -> torch.Tensor:
        """Resample [3, H, W] RGB. Pixels outside the fisheye image are zero."""
        return self._sample(image, "bilinear")

    def depth(self, depth_mm: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Return z-depth in meters and its valid mask, both [size, size]."""
        # nearest sampling avoids blending depths across object boundaries
        # or blending valid pixels with invalid ones.
        raw = torch.from_numpy(depth_mm.astype(np.float32))[None]
        ray_mm = self._sample(raw, "nearest")[0]
        valid = self.valid.clone()
        for value in INVALID_DEPTH_MM:
            valid &= ray_mm != value
        depth_z = ray_mm / 1000.0 * self.ray_to_z
        return torch.where(valid, depth_z, torch.zeros_like(depth_z)), valid


class ASEDataset(Dataset):
    """
    Undistorted single frames from one scene-level split, or from every scene.

    Each item contains:
        image        float32 [3, size, size], ImageNet-normalized
        image_valid  bool    [size, size], False outside the fisheye image
        intrinsics   float32 [3, 3]
        scene_id, frame_id   ints
    and, when load_depth=True:
        depth        float32 [size, size], z-depth in meters (0 if invalid)
        depth_valid  bool    [size, size]

    Args:
        split: "train", "val" or "test", based on the scene ID. "all" uses every
            scene in root. Only use it for a separate folder, such as scenes
            400-409, so training scenes aren't included.
        size: Output side length; must be a multiple of 14.
        focal: Pinhole focal length in pixels. A smaller value gives a wider
            view. By default, it's the native focal length scaled to ``size``.
        frame_selection: "even" or "first", as in select_frames().
        max_frames_per_scene: Use at most this many frames from each scene,
            so long scenes don't dominate. None keeps every frame.
        rotate_cw90: Rotate 90 degrees clockwise after undistortion. Check the
            direction in the check_ase.py previews.
        load_depth: Set to False when only teacher outputs are needed.
        raw_fisheye: Match the RepViT branch's evaluation instead: crop the
            center of the raw fisheye frame to size x size, without undistorting
            or rotating it, and use ASE's raw ray distance (mm / 1000) as depth.
            Only 0 and 65535 are masked, and image_valid is True everywhere.
            There are no intrinsics, because the image isn't a pinhole camera.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        size: int = 700,
        focal: float | None = None,
        max_frames_per_scene: int | None = MAX_FRAMES_PER_SCENE,
        frame_selection: str = "even",
        rotate_cw90: bool = True,
        load_depth: bool = True,
        raw_fisheye: bool = False,
    ):
        if split not in (*SPLITS, "all"):
            raise ValueError(f"split must be one of {SPLITS} or 'all', got {split!r}")
        if size <= 0 or size % PATCH_SIZE:
            raise ValueError(f"size must be a positive multiple of {PATCH_SIZE}, got {size}")
        if max_frames_per_scene is not None and max_frames_per_scene < 1:
            raise ValueError("max_frames_per_scene must be at least 1, or None")
        if frame_selection not in FRAME_SELECTIONS:
            raise ValueError(f"frame_selection must be one of {FRAME_SELECTIONS}, "
                             f"got {frame_selection!r}")

        # the raw frames are never rotated, as in the RepViT branch.
        self.rotate_cw90 = rotate_cw90 and not raw_fisheye
        self.load_depth = load_depth
        self.raw_fisheye = raw_fisheye
        self.size = size
        self.samples: list[tuple[int, int, Path, Path | None]] = []
        for scene in list_scenes(root):
            scene_id = int(scene.name)
            if split != "all" and scene_split(scene_id) != split:
                continue
            rgb = rgb_frames(scene)
            depth = depth_frames(scene) if load_depth else {}
            for frame_id in select_frames(rgb, max_frames_per_scene, frame_selection):
                if load_depth and frame_id not in depth:
                    raise FileNotFoundError(
                        f"Scene {scene_id}, frame {frame_id} has RGB but no matching depth "
                        f"in {scene / 'depth'}. Run check_ase.py to see the actual layout.")
                self.samples.append((scene_id, frame_id, rgb[frame_id], depth.get(frame_id)))
        if not self.samples:
            raise RuntimeError(f"No {split!r} frames found in {root}. Scene IDs ending in "
                               "8 are val, 9 are test, and all others are train.")

        # the raw frames don't need a camera mapping.
        self.camera = None if raw_fisheye else FisheyeToPinhole(size, focal)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def _orient(self, x: torch.Tensor) -> torch.Tensor:
        # with dims=(-2, -1), k=-1 is clockwise. contiguous() makes the result
        # safe to batch in DataLoader workers.
        return torch.rot90(x, k=-1, dims=(-2, -1)).contiguous() if self.rotate_cw90 else x

    def _crop(self, x: torch.Tensor) -> torch.Tensor:
        """
        Take the center size x size pixels of a raw frame [..., H, W].
        """
        height, width = x.shape[-2:]
        if min(height, width) < self.size:
            raise ValueError(f"The raw frame is {height}x{width}, smaller than {self.size}")
        top, left = (height - self.size) // 2, (width - self.size) // 2
        return x[..., top:top + self.size, left:left + self.size].contiguous()

    def _raw_item(self, scene_id: int, frame_id: int, rgb_path: Path,
                  depth_path: Path | None) -> dict:
        image = self._crop(load_rgb(rgb_path))
        item = {
            "image": (image - self.mean) / self.std,
            "image_valid": torch.ones(self.size, self.size, dtype=torch.bool),
            "scene_id": scene_id,
            "frame_id": frame_id,
        }
        if self.load_depth:
            raw = self._crop(torch.from_numpy(load_depth_mm(depth_path).astype(np.float32)))
            valid = torch.ones_like(raw, dtype=torch.bool)
            for value in INVALID_DEPTH_MM:
                valid &= raw != value
            item["depth"] = torch.where(valid, raw / 1000.0, torch.zeros_like(raw))
            item["depth_valid"] = valid
        return item

    def __getitem__(self, index: int) -> dict:
        scene_id, frame_id, rgb_path, depth_path = self.samples[index]
        if self.raw_fisheye:
            return self._raw_item(scene_id, frame_id, rgb_path, depth_path)
        image = self.camera.rgb(load_rgb(rgb_path))
        item = {
            "image": self._orient((image - self.mean) / self.std),
            "image_valid": self._orient(self.camera.valid),
            "intrinsics": self.camera.intrinsics(),
            "scene_id": scene_id,
            "frame_id": frame_id,
        }
        if self.load_depth:
            depth, valid = self.camera.depth(load_depth_mm(depth_path))
            item["depth"] = self._orient(depth)
            item["depth_valid"] = self._orient(valid)
        return item
