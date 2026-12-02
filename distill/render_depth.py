"""Render raw 700x700 depth / error images (no axes, titles or colorbars), one file per scene, in the shared colormaps.

  python -m distill.render_depth --ckpt runs/stage1_s320/last.pt --out-dir runs/stage1_s320/render_400-409     (GPU: run_render_depth.sh)

Per scene it takes the first --first-per-scene consecutive frames (default 20, same selection as the eval's FIRST_PER_SCENE=20),
center-cropped to 700x700 exactly like the eval: 10 scenes x 20 frames = 200 files per --which.
  --which student   the student's depth                       (default)
          teacher   DA3-LARGE depth
          gt        ground-truth depth (invalid pixels gray)
          error     relative error |student - ref| / ref      (--error-ref teacher | gt)
Depth colormap: near = light blue ... far = dark navy. Range per image = 2nd-98th percentile of that image's ground-truth
depth, shared by gt / teacher / student; values outside it get the end colors. Predictions are median-scaled to the ground
truth first (DA3 depth is only defined up to scale, same as the eval). Error colormap: white (0%) to dark brown (>= 20%).
Files: scene<ID>_f<FRAME>_<model>_<which>.png, plus manifest.json with the color range used for each scene.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill.data import list_frames  # noqa: E402
from distill.eval_stage1 import EvalSet, load_models, predict  # noqa: E402
from distill.models import _Fp32Out  # noqa: E402

DEPTH_CMAP = LinearSegmentedColormap.from_list("depth", ["#f3f9ff", "#9dc8f7", "#338ced", "#1757ac", "#071f42"])
ERROR_CMAP = LinearSegmentedColormap.from_list("error", ["#ffffff", "#fbc4a4", "#f47230", "#a83c0b", "#481803"])
INVALID_RGB = (0x9c, 0x9c, 0x9c)
ERROR_MAX = 0.20


def colorize(values: np.ndarray, vmin: float, vmax: float, cmap, invalid: np.ndarray | None = None) -> Image.Image:
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    rgb = (cmap(t)[..., :3] * 255).round().astype(np.uint8)
    if invalid is not None:
        rgb[invalid] = INVALID_RGB
    return Image.fromarray(rgb, "RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, default=Path("distill/splits/ase_400-409_extra.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--which", default="student", choices=["student", "teacher", "gt", "error"])
    ap.add_argument("--error-ref", default="teacher", choices=["teacher", "gt"])
    ap.add_argument("--first-per-scene", type=int, default=20, help="first N consecutive frames of every scene")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--size", default="max", help="'max' = 700x700 center crop")
    ap.add_argument("--model-tag", default=None, help="name used in the file names (default: student arch from the checkpoint)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    split = json.load(open(a.split_file))
    root = Path(split["root_hint"])
    net = student = None
    if a.which != "gt":
        net, student, ck = load_models(argparse.Namespace(ckpt=a.ckpt, random_teacher=a.random_teacher), device)
        tag = a.model_tag or torch.load(a.ckpt, map_location="cpu", weights_only=False)["args"]["student"]
        sbb = _Fp32Out(student)
    else:
        tag = a.model_tag or "ground_truth"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}

    for scene in split[a.split]:
        files = list_frames(root, 1, None, scenes=[scene])[: a.first_per_scene]
        ds = EvalSet([[f] for f in files], a.size)
        for b0 in range(0, len(files), a.batch_size):
            items = [ds[i] for i in range(b0, min(b0 + a.batch_size, len(files)))]    # each: x (1,3,H,W), gt (1,H,W)
            if a.which != "gt":
                x5 = torch.stack([it[0] for it in items]).to(device)                    # (B,1,3,H,W)
                T = predict(net, net.backbone, x5, amp)[:, 0].cpu()
                S_ = predict(net, sbb, x5, amp)[:, 0].cpu()
            for j, (x, gt, _) in enumerate(items):
                f = files[b0 + j]
                g = gt[0].numpy()
                valid = g > 0
                lo, hi = np.percentile(g[valid], [2, 98])

                def scaled(depth: torch.Tensor) -> np.ndarray:         # median-scale a prediction to the ground truth
                    d = depth.numpy()
                    return d * (np.median(g[valid]) / max(float(np.median(d[valid])), 1e-6))

                if a.which == "gt":
                    img = colorize(g, lo, hi, DEPTH_CMAP, invalid=~valid)
                else:
                    t, s = scaled(T[j]), scaled(S_[j])
                    if a.which == "teacher":
                        img = colorize(t, lo, hi, DEPTH_CMAP)
                    elif a.which == "student":
                        img = colorize(s, lo, hi, DEPTH_CMAP)
                    else:
                        ref = t if a.error_ref == "teacher" else g
                        err = np.abs(s - ref) / np.maximum(ref, 1e-6)
                        img = colorize(err, 0.0, ERROR_MAX, ERROR_CMAP, invalid=None if a.error_ref == "teacher" else ~valid)
                if img.size != (700, 700):
                    print(f"[warn] scene {scene}: image is {img.size[0]}x{img.size[1]}, not 700x700", flush=True)
                name = f"scene{scene}_f{Path(f).stem[-7:]}_{tag}_{a.which if a.which != 'error' else 'error_vs_' + a.error_ref}.png"
                img.save(a.out_dir / name)
                manifest[name] = dict(scene=scene, frame=Path(f).name, size=list(img.size),
                                      color_range=None if a.which == "error" else [float(lo), float(hi)],
                                      error_range=[0.0, ERROR_MAX] if a.which == "error" else None, median_scaled_to_gt=a.which != "gt")
        print(f"scene {scene}: {len(files)} images written", flush=True)
    (a.out_dir / f"manifest_{a.which}.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
