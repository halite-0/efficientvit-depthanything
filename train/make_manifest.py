"""Build the fixed data manifest for the standardized stage-1 distillation (same frames for every student).

  python -m train.make_manifest --root ~/orcd/scratch/ase_0-399 --out train/manifests/ase_stage1_seed0.json

Rules (all deterministic, seed 0 by default):
  * scenes 0-399; scenes with < 64 frames are dropped (393 remain)
  * kept scenes in ID order: first 360 = train, next 20 = val, the rest unused (test is separate: scenes 400-409, first 20 frames)
  * every scene gets 16 windows of 4 frames = 64 frames. The scene is cut into 16 equal stretches; in each stretch one window is drawn:
    a random gap g in [3, 12] frames (capped so the window fits in the stretch: g <= (stretch_len-1)//3, so a 64-frame scene uses g=1 and
    the windows tile it exactly) and a random start. Frames of a window are start, start+g, start+2g, start+3g -> the 4 views overlap.
The manifest stores the per-scene frame counts, so later runs never have to scan the data again.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VIEWS, WINDOWS, GAP_RANGE, MIN_FRAMES, N_TRAIN, N_VAL = 4, 16, (3, 12), 64, 360, 20


def count_frames(scene_dir: Path) -> int:
    """Frames = rows of trajectory.csv minus its header (matches the number of rgb/depth files)."""
    with open(scene_dir / "trajectory.csv", "rb") as f:
        return sum(1 for _ in f) - 1


def windows_for(scene: int, n_frames: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, scene]))      # independent of the order scenes are processed in
    edges = [n_frames * i // WINDOWS for i in range(WINDOWS + 1)]
    out = []
    for i in range(WINDOWS):
        a, n = edges[i], edges[i + 1] - edges[i]                              # this stretch: frames a .. a+n-1
        g_max = (n - 1) // (VIEWS - 1)
        lo, hi = min(GAP_RANGE[0], g_max), min(GAP_RANGE[1], g_max)
        g = int(rng.integers(lo, hi + 1))
        span = (VIEWS - 1) * g + 1
        start = a + int(rng.integers(0, n - span + 1))
        out.append([start + g * k for k in range(VIEWS)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("~/orcd/scratch/ase_0-399").expanduser())
    ap.add_argument("--out", type=Path, default=Path("train/manifests/ase_stage1_seed0.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=399)
    a = ap.parse_args()

    counts = {s: count_frames(a.root / str(s)) for s in range(a.first, a.last + 1)}
    dropped = {s: n for s, n in counts.items() if n < MIN_FRAMES}
    kept = [s for s in counts if s not in dropped]
    train, val, unused = kept[:N_TRAIN], kept[N_TRAIN:N_TRAIN + N_VAL], kept[N_TRAIN + N_VAL:]
    windows = {str(s): windows_for(s, counts[s], a.seed) for s in train + val}
    for s in train + val:                                                    # sanity: the first and last frame of every scene exist
        for f in (0, counts[s] - 1):
            assert (a.root / str(s) / "rgb" / f"vignette{f:07d}.jpg").exists(), (s, f)
    manifest = dict(
        version=1, seed=a.seed, views=VIEWS, windows_per_scene=WINDOWS, gap_range=list(GAP_RANGE), min_frames=MIN_FRAMES,
        rule=__doc__.split("Rules")[1].split('The manifest')[0].strip(), root_hint=str(a.root),
        dropped={str(s): n for s, n in dropped.items()}, train=train, val=val, unused=unused,
        frames={str(s): counts[s] for s in train + val}, windows=windows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest))
    gaps = [w[1] - w[0] for s in train for w in windows[str(s)]]
    print(f"scenes {a.first}-{a.last}: kept {len(kept)}, dropped {len(dropped)} {sorted(dropped)}")
    print(f"train {len(train)} (ids {train[0]}-{train[-1]}), val {len(val)} (ids {val[0]}-{val[-1]}), unused {len(unused)}")
    print(f"windows: {len(train) * WINDOWS} train + {len(val) * WINDOWS} val; train gap mean {np.mean(gaps):.1f}, min {min(gaps)}, max {max(gaps)}")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
