#!/usr/bin/env python3
"""Local CPU demo: take a photo (webcam) or pass an image, run the distilled TinyViT-DA3, show depth.

    # webcam: SPACE = capture + run, q = quit
    python scripts/distillation/live_demo.py --model tinyvit_pinhole_demo.pt --camera
    # one image (phone photo etc.)
    python scripts/distillation/live_demo.py --model tinyvit_pinhole_demo.pt --image photo.jpg
    # add --compare to also run the original DA3-GIANT on each photo: photo | TinyViT | DA3-GIANT

Each run saves demo_out/<name>_depth.png (RGB | depth side by side) and prints the latency;
--camera also saves the raw capture as demo_out/captureNNN.jpg. Only feed raw photos to --image,
never a *_depth.png (that is already the result).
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


def load_teacher(repo: str):
    """Original DA3 (e.g. depth-anything/DA3-GIANT) on CPU, depth-only head. Built from DA3's yaml and
    filled one tensor at a time from the HF safetensors (cached after the first ~5.4 GB download), so
    peak RAM stays ~1x the model and DA3's heavy export dependencies are never imported."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    net = create_object(load_config(MODEL_REGISTRY[repo.split("/")[-1].lower()])).eval()
    params = {**dict(net.named_parameters()), **dict(net.named_buffers())}
    seen = set()
    with torch.no_grad(), safe_open(hf_hub_download(repo, "model.safetensors"), "pt") as f:
        for key in f.keys():
            name = key.removeprefix("model.")
            if name in params:
                params[name].copy_(f.get_tensor(key))
                seen.add(name)
    missing = [n for n, _ in net.named_parameters() if n not in seen]
    if missing:
        raise SystemExit(f"{repo}: {len(missing)} weights missing from the checkpoint, e.g. {missing[:3]}")
    K.make_head_depth_only(net.head)
    return net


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


def render(rgb, preds):
    """preds: list of (label, depth, ms). With two, the student is median-scaled to the teacher (last)
    and both share the teacher's colour range, so the maps are directly comparable."""
    import cv2
    ref = preds[-1][1]
    valid = np.isfinite(ref) & (ref > 0)
    lo, hi = depth_range(ref, valid)
    panels = [rgb]
    for label, depth, ms in preds:
        v = np.isfinite(depth) & (depth > 0)
        if depth is not ref and (v & valid).sum() > 10:
            depth = depth * (np.median(ref[v & valid]) / np.median(depth[v & valid]))
        panels.append(colorize_depth(depth, lo, hi, v))
    bgr = cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR)
    w = rgb.shape[1]
    for i, (label, _, ms) in enumerate(preds, start=1):
        txt = f"{label}  {ms / 1e3:.1f} s" if ms >= 1e3 else f"{label}  {ms:.0f} ms"
        cv2.putText(bgr, txt, (i * w + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(bgr, txt, (i * w + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bgr, "CPU", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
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
    p.add_argument("--compare", action="store_true",
                   help="also run the original DA3 teacher on each photo (needs ~12 GB RAM, ~5.4 GB download)")
    p.add_argument("--teacher", default="depth-anything/DA3-GIANT", help="HF repo of the DA3 model to compare")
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
    teacher = None
    if a.compare:
        print(f"loading {a.teacher} (first time downloads ~5.4 GB) ...", flush=True)
        teacher = load_teacher(a.teacher)
        print(f"loaded {a.teacher}: encoder {sum(p.numel() for p in teacher.backbone.parameters()) / 1e6:.0f}M params")
    tname = a.teacher.split("/")[-1]
    with torch.inference_mode():  # warm-up so the first real run is timed fairly
        for m in (net, teacher):
            if m is not None:
                m(torch.zeros(1, 1, 3, 140, 140), None, None, [], False, False, K.REF_VIEW_STRATEGY)

    def process(img, name):
        depth, rgb, ms = run(net, img, res)
        frame = render(rgb, [("TinyViT", depth, ms)])
        print(f"{name}: TinyViT {ms:.0f} ms", flush=True)
        np.save(out / f"{name}_depth.npy", depth)
        if teacher is not None:
            if not a.no_window:  # show the student right away while the teacher runs
                cv2.imshow("depth", frame)
                cv2.waitKey(1)
            print(f"{name}: running {tname} ...", flush=True)
            tdepth, _, tms = run(teacher, img, res)
            np.save(out / f"{name}_{tname.lower()}_depth.npy", tdepth)
            frame = render(rgb, [("TinyViT", depth, ms), (tname, tdepth, tms)])
            print(f"{name}: {tname} {tms:.0f} ms ({tms / ms:.1f}x slower)")
        cv2.imwrite(str(out / f"{name}_depth.png"), frame)
        print(f"  -> {out / (name + '_depth.png')}")
        if not a.no_window:
            cv2.imshow("depth", frame)
        return frame

    if a.image:
        for f in a.image:
            if Path(f).stem.endswith("_depth"):
                print(f"skipping {f}: that is already a result (photo | depth), not a photo")
                continue
            process(ImageOps.exif_transpose(Image.open(f)).convert("RGB"), Path(f).stem)
            if not a.no_window:
                print("press any key in the window (or close it) for the next image")
                # poll instead of waitKey(0) so Ctrl+C in the terminal and closing the window work
                while cv2.waitKey(100) == -1 and cv2.getWindowProperty("depth", cv2.WND_PROP_VISIBLE) >= 1:
                    pass
        cv2.destroyAllWindows()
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
            cv2.imwrite(str(out / f"capture{n:03d}.jpg"), frame)  # raw photo, reusable with --image
            process(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), f"capture{n:03d}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
