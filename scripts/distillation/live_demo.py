#!/usr/bin/env python3
"""Local CPU demo: take a photo (webcam) or pass an image, run the distilled TinyViT-DA3, show depth.

    # webcam: SPACE = capture + run, q = quit
    python scripts/distillation/live_demo.py --model tinyvit_pinhole_demo.pt --camera
    # one image (phone photo etc.)
    python scripts/distillation/live_demo.py --model tinyvit_pinhole_demo.pt --image photo.jpg

Each run saves demo_out/<name>_depth.png (RGB | depth side by side) and prints the latency.
Depth is relative (no metric scale); colours use the image's own 2nd-98th percentile.

--slim IN OUT writes a half-size checkpoint for copying (weights stored fp16, run in fp32):
    python scripts/distillation/live_demo.py --slim results/distill/tinyvit_pinhole/tinyvit_da3_standalone.pt tinyvit_pinhole_demo.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import kd_utils as K
from depth_colors import colorize_depth, depth_range


def slim(src: str, dst: str):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    for k in ("student", "head", "cam_dec", "cam_enc"):  # store fp16; load_state_dict casts back to fp32
        if ck.get(k) is not None:
            ck[k] = {n: t.half() if t.is_floating_point() else t for n, t in ck[k].items()}
    torch.save(ck, dst)
    print(f"wrote {dst} ({Path(dst).stat().st_size / 1e6:.0f} MB)")


def load(path: str, threads: int):
    from standalone import load_standalone
    torch.set_num_threads(threads)
    net, ck = load_standalone(path)
    K.make_head_depth_only(net.head)
    return net.eval(), ck


def run(net, img, res: int):
    """img: PIL RGB -> (depth [h,w] float32, input RGB [h,w,3] uint8, ms)."""
    from depth_anything_3.utils.io.input_processor import InputProcessor
    t0 = time.perf_counter()
    x, _, _ = InputProcessor()([img], None, None, res, "upper_bound_resize", num_workers=1, sequential=True)
    x = x.float()[None]
    with torch.inference_mode():
        out = net(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
    ms = (time.perf_counter() - t0) * 1e3
    depth = out.depth[0, 0].float().numpy()
    h, w = depth.shape
    rgb = np.asarray(img.resize((w, h)))
    return depth, rgb, ms


def render(depth, rgb, ms, label=""):
    valid = np.isfinite(depth) & (depth > 0)
    lo, hi = depth_range(depth, valid)
    panel = np.concatenate([rgb, colorize_depth(depth, lo, hi, valid)], axis=1)
    import cv2
    bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
    cv2.putText(bgr, f"TinyViT-DA3 {label} {ms:.0f} ms (CPU)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return bgr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="tinyvit_pinhole_demo.pt")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--image", nargs="+", help="image file(s)")
    g.add_argument("--camera", action="store_true", help="webcam: SPACE captures, q quits")
    g.add_argument("--slim", nargs=2, metavar=("IN", "OUT"))
    p.add_argument("--cam-index", type=int, default=0)
    p.add_argument("--res", type=int, default=0, help="long side (default: training res from checkpoint)")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--out", default="demo_out")
    p.add_argument("--no-window", action="store_true", help="save PNGs only")
    a = p.parse_args()
    if a.slim:
        return slim(*a.slim)
    if not (a.image or a.camera):
        p.error("give --image or --camera")

    import cv2
    from PIL import Image, ImageOps
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net, ck = load(a.model, a.threads)
    res = a.res or int(ck.get("process_res", 504))
    print(f"loaded {a.model}: student {sum(p.numel() for p in net.backbone.parameters()) / 1e6:.1f}M params, "
          f"res {res}, {torch.get_num_threads()} threads")
    with torch.inference_mode():  # warm-up so the first real run is timed fairly
        net(torch.zeros(1, 1, 3, 14 * (res // 14), 14 * (res // 14)), None, None, [], False, False,
            K.REF_VIEW_STRATEGY)

    def process(img, name):
        depth, rgb, ms = run(net, img, res)
        frame = render(depth, rgb, ms)
        cv2.imwrite(str(out / f"{name}_depth.png"), frame)
        np.save(out / f"{name}_depth.npy", depth)
        print(f"{name}: {ms:.0f} ms -> {out / (name + '_depth.png')}")
        if not a.no_window:
            cv2.imshow("depth", frame)
        return frame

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
            process(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), f"capture{n:03d}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
