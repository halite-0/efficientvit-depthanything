#!/usr/bin/env python3
"""CPU demo of the standardized TinyViT student against DA3-GIANT: photo | TinyViT depth | DA3-GIANT depth.

Loads the student from train.py's checkpoint (best.pt) the same way evaluation/ does, so the demo runs
exactly the evaluated model: student encoder -> DA3's frozen depth-only head. Run from the repo root:

    # one or more photos (phone photos etc.)
    PYTHONPATH=. python tinyvit/live_demo_teacher_ref.py --ckpt best.pt --image photo.jpg
    # webcam: SPACE = capture + run, q = quit
    PYTHONPATH=. python tinyvit/live_demo_teacher_ref.py --ckpt best.pt --camera
    # student only (skips timing DA3's ~1.1B-parameter encoder; DA3's head is still loaded)
    PYTHONPATH=. python tinyvit/live_demo_teacher_ref.py --ckpt best.pt --image photo.jpg --no-teacher

Each photo is center-cropped to a square and resized to 700x700, the training resolution. Each run saves
demo_out/<name>_compare_tref.png and prints both latencies. Same as live_demo.py, but DA3-GIANT is the colour
reference: depth is relative (no metric scale), so TinyViT is median-scaled to DA3, and both panels use DA3's
2nd-98th percentile (TinyViT's own with --no-teacher). This matches evaluation/'s student_vs_teacher comparison.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

# DA3 imports pycolmap at load time but only uses it for COLMAP export. pycolmap ships its own libomp, which
# aborts on macOS next to torch's ("OMP: Error #15"), so the demo never loads the real one.
sys.modules["pycolmap"] = types.ModuleType("pycolmap")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_colors import colorize_depth, depth_range  # noqa: E402

SIZE = 700


def prepare(img):
    """PIL RGB -> (normalized input [1, 1, 3, SIZE, SIZE], displayed RGB [SIZE, SIZE, 3] uint8)."""
    from train.data import IMAGENET_MEAN, IMAGENET_STD
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE))
    rgb = np.asarray(img, dtype=np.uint8).copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD)[None, None], rgb


@torch.inference_mode()
def predict(net, student, x):
    """-> {model: (depth [SIZE, SIZE] float32, ms)}; ms covers encoder + depth head."""
    from train.teacher import features, head_depth
    out = {}
    encoders = [("TinyViT", lambda: student(x)[0])] + ([("DA3-GIANT", lambda: features(net, x))] if net.use_teacher else [])
    for name, encode in encoders:
        t0 = time.perf_counter()
        depth = head_depth(net, encode(), SIZE, SIZE)
        out[name] = (depth[0, 0].numpy(), (time.perf_counter() - t0) * 1e3)
    return out


def render(rgb, preds):
    import cv2
    ref_name = "DA3-GIANT" if "DA3-GIANT" in preds else "TinyViT"
    ref = preds[ref_name][0]
    valid = np.isfinite(ref) & (ref > 0)
    lo, hi = depth_range(ref, valid)
    panels, labels = [rgb], ["photo"]
    for name, (depth, ms) in preds.items():
        if name != ref_name:  # relative depth: put TinyViT on DA3's scale
            depth = depth * np.median(ref[valid]) / np.median(depth[valid])
        panels.append(colorize_depth(depth, lo, hi, valid))
        labels.append(f"{name} {ms / 1000:.2f} s")
    bgr = cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR)
    for i, text in enumerate(labels):
        cv2.putText(bgr, text, (i * SIZE + 12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    if len(preds) > 1:
        ms = [m for _, m in preds.values()]
        cv2.putText(bgr, f"{ms[1] / ms[0]:.1f}x faster", (SIZE + 12, SIZE - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return bgr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="student checkpoint from train.py (best.pt)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", nargs="+", help="image file(s)")
    g.add_argument("--camera", action="store_true", help="webcam: SPACE captures, q quits")
    p.add_argument("--cam-index", type=int, default=0)
    p.add_argument("--no-teacher", action="store_true", help="only run TinyViT")
    p.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    p.add_argument("--threads", type=int, default=8, help="8 matches results/latency_*.csv")
    p.add_argument("--out", default="demo_out")
    p.add_argument("--no-window", action="store_true", help="save PNGs only (e.g. on the cluster)")
    a = p.parse_args()

    import cv2
    from PIL import Image, ImageOps
    from evaluation.common import load_models
    from train.teacher import make_head_depth_only

    torch.set_num_threads(a.threads)
    net, student, info = load_models(Path(a.ckpt), a.teacher, torch.device("cpu"))
    make_head_depth_only(net.head)
    net.use_teacher = not a.no_teacher
    print(f"loaded {info.get('trunk')} (params {info.get('params_m')} M, step {info.get('step')}), "
          f"{torch.get_num_threads()} threads", flush=True)
    predict(net, student, torch.zeros(1, 1, 3, SIZE, SIZE))  # warm-up so the first real run is timed fairly
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def process(img, name):
        x, rgb = prepare(img)
        preds = predict(net, student, x)
        frame = render(rgb, preds)
        cv2.imwrite(str(out / f"{name}_compare_tref.png"), frame)
        print(f"{name}: " + ", ".join(f"{m} {ms:.0f} ms" for m, (_, ms) in preds.items())
              + f" -> {out / (name + '_compare_tref.png')}", flush=True)
        if not a.no_window:
            cv2.imshow("photo | TinyViT | DA3-GIANT", frame)

    if a.image:
        for f in a.image:
            process(ImageOps.exif_transpose(Image.open(f)).convert("RGB"), Path(f).stem)
            if not a.no_window:
                cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(a.cam_index)
    if not cap.isOpened():
        raise SystemExit("could not open the webcam (check camera permissions for your terminal)")
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("camera (SPACE = run, q = quit)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            n += 1
            cv2.imwrite(str(out / f"capture{n:03d}.jpg"), frame)
            process(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), f"capture{n:03d}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
