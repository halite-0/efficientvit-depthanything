#!/usr/bin/env python3
"""Create scene-level ASE manifests and read RGB frames directly from ZIP chunks.

The dataset stays compressed on disk. A manifest row describes one scene and
contains evenly sampled RGB member names from its source archive.
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


def read_index(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def split_scenes(rows: list[dict[str, Any]], seed: int = 42):
    """Deterministic scene-level 70/15/15 split, roughly balanced by scene size."""
    rows = [r for r in rows if int(r.get("num_rgb", 0)) > 0]
    rows.sort(key=lambda r: int(r["num_rgb"]))
    rng = random.Random(seed)
    # Shuffle within size-ordered groups, then distribute across split buckets.
    buckets = [[], [], []]
    for start in range(0, len(rows), 15):
        group = rows[start:start + 15]
        rng.shuffle(group)
        for i, row in enumerate(group):
            buckets[i % 3].append(row)
    # Rebalance to exact approximate fractions while preserving size diversity.
    ordered = [r for bucket in buckets for r in bucket]
    rng.shuffle(ordered)
    n = len(ordered)
    n_train = round(0.70 * n)
    n_val = round(0.15 * n)
    return {
        "train": ordered[:n_train],
        "val": ordered[n_train:n_train + n_val],
        "test": ordered[n_train + n_val:],
    }


def archive_rgb_members(zf: zipfile.ZipFile, scene_id: int) -> list[str]:
    prefix = f"{scene_id}/rgb/"
    members = [
        n for n in zf.namelist()
        if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return sorted(members, key=lambda s: Path(s).name)


def evenly_spaced(items: list[str], count: int) -> list[str]:
    if len(items) <= count:
        return items
    if count <= 1:
        return [items[len(items) // 2]]
    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[i] for i in indices]


def create_manifests(index_json: Path, zip_root: Path, out_dir: Path,
                     frames_per_scene: int, min_frames: int, seed: int, single_split: str = ""):
    rows = read_index(index_json)
    if single_split:
        rows = sorted((r for r in rows if int(r.get("num_rgb", 0)) > 0), key=lambda r: int(r["scene_id"]))
        splits = {single_split: rows}
    else:
        splits = split_scenes(rows, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, split_rows in splits.items():
        output = out_dir / f"{split}.jsonl"
        written = 0
        with output.open("w") as f:
            for row in split_rows:
                if int(row.get("num_rgb", 0)) < min_frames:
                    continue
                archive = zip_root / row["archive"]
                if not archive.is_file():
                    raise FileNotFoundError(f"Missing ASE archive: {archive}")
                scene_id = int(row["scene_id"])
                with zipfile.ZipFile(archive) as zf:
                    rgb = archive_rgb_members(zf, scene_id)
                if not rgb:
                    raise RuntimeError(f"No RGB frames for scene {scene_id} in {archive}")
                selected = evenly_spaced(rgb, frames_per_scene)
                record = {
                    "scene_id": scene_id,
                    "archive": str(archive.resolve()),
                    "frames": selected,
                    "all_frames": rgb,  # used by the online-distillation window sampler
                    "num_rgb_available": len(rgb),
                }
                f.write(json.dumps(record) + "\n")
                written += 1
        summary[split] = written
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote manifests to {out_dir}")
    print(json.dumps(summary, indent=2))


class ASEZipSceneDataset(Dataset):
    """One item = one scene's selected RGB frames, decoded lazily from its ZIP."""
    def __init__(self, manifest: str | Path):
        self.rows = [
            json.loads(line) for line in Path(manifest).read_text().splitlines()
            if line.strip()
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        images = []
        with zipfile.ZipFile(row["archive"], "r") as zf:
            for member in row["frames"]:
                with zf.open(member) as stream:
                    image = Image.open(stream).convert("RGB")
                    images.append(image.copy())
        return {"scene_id": row["scene_id"], "images": images,
                "members": row["frames"]}


# ---------------------------------------------------------------------------
# Online-distillation dataset: random multi-view windows, DA3 preprocessing.
# ---------------------------------------------------------------------------

def rgb_to_depth_member(member: str) -> str:
    """'36/rgb/vignette0000044.jpg' -> '36/depth/depth0000044.png' (ASE naming)."""
    return member.replace("/rgb/vignette", "/depth/depth").rsplit(".", 1)[0] + ".png"


class ASEMultiViewDataset(Dataset):
    """One item = `num_views` frames of one scene, preprocessed exactly like DA3.

    mode="train": random window (random start, random stride) -> views overlap, so
                  cross-view attention has something to learn. Re-sampled every call.
    mode="eval":  deterministic window per scene (seeded by scene_id).

    Returns dict(images=[S,3,H,W] float, scene_id, members, [gt_depth=[S,H,W] metres]).
    """

    def __init__(self, manifest, num_views=4, process_res=504,
                 process_res_method="upper_bound_resize", mode="train",
                 stride_range=(3, 15), repeats=1, load_depth=False,
                 depth_scale=1000.0, cos_map=None, frames_per_scene=0, frame_pick="even"):
        """frames_per_scene > 0 (eval only): one item per frame, up to that many evenly spaced
        frames per scene, each run as its own `num_views`-view sample (num_views=1 = monocular).
        """
        self.rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
        if not self.rows:
            raise RuntimeError(f"Empty manifest: {manifest}")
        self.num_views = num_views
        self.process_res = process_res
        self.process_res_method = process_res_method
        self.mode = mode
        self.stride_range = stride_range
        self.repeats = max(1, repeats)
        self.load_depth = load_depth
        self.depth_scale = depth_scale
        # Optional [H,W] cos(theta) map (ase_ray_to_z.py): ray distance -> Z-depth.
        self.cos_map = None
        if cos_map:
            import numpy as np
            self.cos_map = np.load(cos_map).astype(np.float32)
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._rng = None
        self._proc = None
        # Old manifests only have 8 "frames"; fill in the full RGB list from the ZIP.
        missing = [r for r in self.rows if "all_frames" not in r]
        if missing:
            by_archive: dict[str, list] = {}
            for r in missing:
                by_archive.setdefault(r["archive"], []).append(r)
            for archive, rows in by_archive.items():
                with zipfile.ZipFile(archive) as zf:
                    for r in rows:
                        r["all_frames"] = archive_rgb_members(zf, int(r["scene_id"]))
        # Per-frame evaluation: (row, [frame], frame_index) items.
        self.items = None
        if frames_per_scene and mode != "train":
            self.items = []
            for r in self.rows:
                picked = (r["all_frames"][:frames_per_scene] if frame_pick == "first"
                          else evenly_spaced(r["all_frames"], frames_per_scene))
                for k, fr in enumerate(picked):
                    self.items.append((r, [fr], k))

    def __len__(self):
        if self.items is not None:
            return len(self.items)
        return len(self.rows) * (self.repeats if self.mode == "train" else 1)

    def _zip(self, archive: str) -> zipfile.ZipFile:
        # Opened lazily so each DataLoader worker gets its own handle.
        if archive not in self._zips:
            self._zips[archive] = zipfile.ZipFile(archive, "r")
        return self._zips[archive]

    def _select(self, frames: list[str], scene_id: int) -> list[str]:
        n, v = len(frames), self.num_views
        if self.mode == "train":
            if self._rng is None:
                import torch
                self._rng = random.Random(torch.initial_seed())
            rng = self._rng
        else:
            rng = random.Random(10007 * int(scene_id) + 17)
        if n <= v:
            idx = list(range(n)) + [n - 1] * (v - n)
            return [frames[i] for i in idx]
        lo, hi = self.stride_range
        stride = rng.randint(lo, hi)
        stride = max(1, min(stride, (n - 1) // max(1, v - 1)))
        start = rng.randint(0, n - 1 - stride * (v - 1))
        return [frames[start + i * stride] for i in range(v)]

    def __getitem__(self, index: int):
        import numpy as np
        import torch
        if self._proc is None:
            from depth_anything_3.utils.io.input_processor import InputProcessor
            self._proc = InputProcessor()
        frame_index = -1
        if self.items is not None:
            row, members, frame_index = self.items[index]
        else:
            row = self.rows[index % len(self.rows)]
            members = self._select(row["all_frames"], row["scene_id"])
        zf = self._zip(row["archive"])
        images = []
        for m in members:
            with zf.open(m) as stream:
                images.append(Image.open(stream).convert("RGB").copy())
        imgs, _, _ = self._proc(images, None, None, self.process_res,
                                self.process_res_method, num_workers=1, sequential=True)
        out = {"images": imgs.float(), "scene_id": int(row["scene_id"]), "members": members,
               "frame_index": frame_index}
        if self.load_depth:
            H, W = imgs.shape[-2:]

            def resize(a):
                t = torch.from_numpy(a)[None, None]
                return torch.nn.functional.interpolate(t, size=(H, W), mode="nearest")[0, 0]

            z_depths, ray_depths = [], []
            for m in members:
                dm = rgb_to_depth_member(m)
                try:
                    with zf.open(dm) as stream:
                        raw = np.array(Image.open(stream))
                except KeyError:
                    raw = np.zeros((H, W), np.uint16)
                # 0 and 65535 (uint16 max) mark invalid / no-hit pixels in ASE.
                invalid = (raw == 0) | (raw == np.iinfo(np.uint16).max)
                ray = raw.astype(np.float32) / self.depth_scale  # metres along the ray
                ray[invalid] = 0.0
                z = ray
                # Rectified data (rectify_ase.py) already stores pinhole Z-depth.
                if self.cos_map is not None and not row.get("depth_is_z", False):
                    if self.cos_map.shape != ray.shape:
                        raise ValueError(f"cos map {self.cos_map.shape} != depth {ray.shape}")
                    z = ray * self.cos_map
                    z[~np.isfinite(z)] = 0.0
                    ray_depths.append(resize(ray))
                z_depths.append(resize(z))
            out["gt_depth"] = torch.stack(z_depths)  # Z-depth if cos_map given, else ray
            if ray_depths:
                out["gt_depth_ray"] = torch.stack(ray_depths)
        return out


def collate_scenes(batch):
    import torch
    out = {"images": torch.stack([b["images"] for b in batch]),
           "scene_id": [b["scene_id"] for b in batch],
           "members": [b["members"] for b in batch],
           "frame_index": [b.get("frame_index", -1) for b in batch]}
    for key in ("gt_depth", "gt_depth_ray"):
        if key in batch[0]:
            out[key] = torch.stack([b[key] for b in batch])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index-json", required=True,
                   help="Output from the existing index_ase.py script")
    p.add_argument("--zip-root", required=True,
                   help="Directory containing train_chunk_*.zip")
    p.add_argument("--out-dir", default="data/distillation/ase_manifests")
    p.add_argument("--frames-per-scene", type=int, default=8)
    p.add_argument("--min-frames", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--single-split", default="",
                   help="put ALL indexed scenes in this one split (e.g. 'test' for a held-out set)")
    args = p.parse_args()
    create_manifests(Path(args.index_json), Path(args.zip_root), Path(args.out_dir),
                     args.frames_per_scene, args.min_frames, args.seed, args.single_split)


if __name__ == "__main__":
    main()
