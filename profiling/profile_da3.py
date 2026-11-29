"""Stage-level profiler for Depth Anything 3 (DA3).

Answers: "where does DA3 spend its time / FLOPs / memory?" so we know whether
the image encoder (DINOv2 backbone) is worth replacing with a distilled student.

Measurement recipe follows 6.5940 Lab 1: warmup -> synchronize -> time ->
synchronize, repeated; plus torch.profiler for the per-op view.

Stages timed per forward (each averaged over --num-batches):
  preprocess      CPU: image decode/resize/normalize        (InputProcessor)
  h2d             host -> device copy
  patch_embed     backbone: patchify + linear embed
  attn_local      backbone: per-view self-attention blocks (the "encoder-like" part)
  attn_global     backbone: cross-view attention blocks (NOT per-image!)
  mlp             backbone: FFN of every block
  backbone_other  norms / layer-scale / rope / reshapes inside the backbone
  head            DPT/DualDPT depth head
  cam_dec         camera-pose head
  model_other     everything else inside net.forward (cam_enc, sky, glue)
  postprocess     output processor (tensor -> numpy Prediction)

Usage examples
  # real run on ScanNet++
  python profile_da3.py --data-root /path/to/scannetpp --dataset scannetpp --views 8
  python profile_da3.py --data-root /path/to/cityscapes --dataset cityscapes --views 1
  python profile_da3.py --data-root /any/image/folder --views 4      # generic
  # smoke test without data / weights
  python profile_da3.py --synthetic --random-weights --views 2 --num-batches 3
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Depth-Anything-3" / "src"))

# --------------------------------------------------------------------------- #
# device helpers
# --------------------------------------------------------------------------- #

def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Wait for queued kernels so wall-clock time == compute time (Lab 1)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def mem_snapshot_mb(device: torch.device) -> float:
    """Peak (cuda) / current (mps) / max-RSS (cpu) memory in MB."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    if device.type == "mps":
        # MPS has no peak counter; driver_allocated includes cached pool => upper bound
        return torch.mps.driver_allocated_memory() / 2**20
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KB on Linux
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Named presets = (glob relative to --data-root, how to group frames into "scenes").
# Add a line here for any new dataset; nothing else in the profiler is dataset-specific.
PRESETS = {
    "scannetpp": ("*/iphone/rgb/*.jpg", "first"),                  # official layout
    "scannetpp-da3": ("*/merge_dslr_iphone/images/*iphone*.jpg", "first"),  # DA3 benchmark layout
    "ase": ("*/rgb/*.jpg", "first"),                               # Aria Synthetic Environments
    "cityscapes":("leftImg8bit/*/*/*.png", "parent"),             # one group per city
    "generic": ("**/*", "parent"),                                 # any folder of images
}


def discover_scenes(root: Path, glob: str, group_by: str, max_scenes: int) -> dict[str, list[str]]:
    files = sorted(f for f in root.glob(glob) if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"[data] no images matched '{glob}' under {root}. Use --glob / --dataset generic.")
    print(f"[data] '{glob}' matched {len(files)} images (group_by={group_by})")
    scenes: dict[str, list[str]] = defaultdict(list)
    for f in files:
        rel = f.relative_to(root)
        key = {"first": rel.parts[0], "parent": str(rel.parent), "none": "all"}[group_by]
        scenes[key].append(str(f))
    return dict(list(scenes.items())[:max_scenes])


def make_batches(scenes: dict[str, list[str]], views: int, num_batches: int):
    """Each batch = `views` evenly-spaced frames from one scene (wide baseline)."""
    scenes = {k: v for k, v in scenes.items() if len(v) >= views}
    if not scenes:
        sys.exit(f"[data] no scene has >= {views} frames; lower --views or change --group-by")
    batches, names = [], list(scenes)
    i = 0
    while len(batches) < num_batches and names:
        sc = names[i % len(names)]
        fr = scenes[sc]
        # rotate the start offset each time a scene is revisited so batches differ
        off = (i // len(names)) % max(1, len(fr) // views)
        idx = np.linspace(off, len(fr) - 1, views).round().astype(int)
        batches.append((sc, [fr[j] for j in idx]))
        i += 1
    return batches


def synthetic_batches(views: int, num_batches: int, hw=(768, 1024)):
    rng = np.random.default_rng(0)
    return [("synthetic", [rng.integers(0, 255, (*hw, 3), dtype=np.uint8) for _ in range(views)])
            for _ in range(num_batches)]


# --------------------------------------------------------------------------- #
# stage timer (forward hooks)
# --------------------------------------------------------------------------- #

class StageTimer:
    def __init__(self, device):
        self.device, self.cur, self.t0 = device, defaultdict(float), {}
        self.handles, self.enabled = [], False

    def _wrap(self, module, key):
        def pre(_m, _a):
            if self.enabled:
                sync(self.device); self.t0[key] = time.perf_counter()
        def post(_m, _a, _o):
            if self.enabled:
                sync(self.device); self.cur[key] += (time.perf_counter() - self.t0[key]) * 1e3
        self.handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]

    def attach_coarse(self, net):
        """3 hook pairs total -> negligible sync overhead; gives trustworthy absolute times."""
        self._wrap(net.backbone, "backbone")
        self._wrap(net.head, "head")
        if net.cam_dec is not None:
            self._wrap(net.cam_dec, "cam_dec")

    def attach_fine(self, net):
        """Per-block hooks. Many syncs inflate absolute time -> use only for within-backbone shares."""
        bb = net.backbone.pretrained
        alt = bb.alt_start
        self._wrap(net.backbone, "backbone")
        self._wrap(bb.patch_embed, "patch_embed")
        for i, blk in enumerate(bb.blocks):
            is_global = alt != -1 and i >= alt and i % 2 == 1
            self._wrap(blk.attn, "attn_global" if is_global else "attn_local")
            self._wrap(blk.mlp, "mlp")

    def pop(self) -> dict[str, float]:
        out, self.cur = dict(self.cur), defaultdict(float)
        return out

    def detach(self):
        for h in self.handles:
            h.remove()


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def param_table(net) -> dict[str, float]:
    parts = {"backbone": net.backbone, "head": net.head, "cam_dec": net.cam_dec, "cam_enc": net.cam_enc}
    out = {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in parts.items() if m is not None}
    out["total"] = sum(p.numel() for p in net.parameters()) / 1e6
    return out


def count_flops(net, x, autocast_ctx) -> dict[str, float]:
    """GFLOPs per top-level component via torch FlopCounterMode (matmul/conv/sdpa)."""
    from torch.utils.flop_counter import FlopCounterMode
    out = {}
    fc =FlopCounterMode(mods=net, display=False, depth=3)
    with fc, torch.inference_mode(), autocast_ctx():
        net(x, None, None, [], False, False, "saddle_balanced")
    counts = fc.get_flop_counts()
    for mod_name, ops in counts.items():
        if mod_name != "Global":
            out[mod_name] = sum(ops.values()) / 1e9
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, help="dataset root directory")
    ap.add_argument("--dataset", default="generic", choices=list(PRESETS),
                    help="layout preset (glob + grouping); override with --glob/--group-by")
    ap.add_argument("--glob", help="custom glob relative to data-root, e.g. '*/iphone/rgb/*.jpg'")
    ap.add_argument("--group-by", choices=["first", "parent", "none"],
                    help="what counts as a scene: first path component, parent dir, or all-in-one")
    ap.add_argument("--synthetic", action="store_true", help="random images (no dataset needed)")
    ap.add_argument("--scenes", type=int, default=5, help="max scenes to sample")
    ap.add_argument("--views", type=int, default=4, help="images per forward pass (multi-view)")
    ap.add_argument("--num-batches", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--model", default="depth-anything/DA3-LARGE", help="HF id or local dir")
    ap.add_argument("--model-name", default="da3-large", help="config preset (used with --random-weights)")
    ap.add_argument("--random-weights", action="store_true", help="skip download; timing is unaffected")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--no-flops", action="store_true")
    ap.add_argument("--op-profile", action="store_true", help="also dump torch.profiler op table")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = args.dtype
    if dtype == "auto":  # DA3 uses bf16 on CUDA; fp32 elsewhere keeps numerics simple
        dtype = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    tdtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]

    def autocast_ctx():
        return torch.autocast(device.type, dtype=tdtype) if tdtype else torch.autocast(device.type, enabled=False)

    # ---- model ----
    from depth_anything_3.api import DepthAnything3
    print(f"[model] device={device} dtype={dtype}")
    if args.random_weights:
        model = DepthAnything3(model_name=args.model_name)
    else:
        model = DepthAnything3.from_pretrained(args.model)
    model = model.to(device).eval()
    net = model.model
    if not hasattr(net, "backbone") or not hasattr(net, "head"):
        sys.exit("[model] this preset has a nested architecture; use da3-small/base/large/giant.")
    model.device = device

    # ---- data ----
    if args.synthetic:
        batches = synthetic_batches(args.views, args.num_batches)
    else:
        if not args.data_root:
            sys.exit("pass --data-root (or --synthetic for a smoke test)")
        glob, group = PRESETS[args.dataset]
        glob, group = args.glob or glob, args.group_by or group
        scenes = discover_scenes(args.data_root, glob, group, args.scenes)
        batches = make_batches(scenes, args.views, args.num_batches)
    print(f"[data] {len(batches)} batches x {args.views} views")

    # ---- static: params ----
    params = param_table(net)
    print("[params] (M) " + ", ".join(f"{k}={v:.1f}" for k, v in params.items()))

    coarse, fine = StageTimer(device), StageTimer(device)
    coarse.attach_coarse(net)
    fine.attach_fine(net)
    rows, flops, shape = [], {}, None

    def run_one(paths, record=True):
        nonlocal shape
        t = {}
        t0 = time.perf_counter()
        imgs_cpu, _, _ = model.input_processor(paths, None, None, args.process_res, "upper_bound_resize")
        t["preprocess"] = (time.perf_counter() - t0) * 1e3

        sync(device); t0 = time.perf_counter()
        x = imgs_cpu.to(device)[None].float()
        sync(device); t["h2d"] = (time.perf_counter() - t0) * 1e3
        shape = tuple(x.shape)

        # pass 1 (coarse hooks): absolute stage times
        coarse.enabled = True
        sync(device); t0 = time.perf_counter()
        with torch.inference_mode(), autocast_ctx():
            raw = net(x, None, None, [], False, False, "saddle_balanced")
        sync(device); fwd = (time.perf_counter() - t0) * 1e3
        coarse.enabled = False
        t.update(coarse.pop()); t["net_forward"] = fwd

        # pass 2 (fine hooks): only used to split the backbone into attn/mlp/...
        fine.enabled = True
        with torch.inference_mode(), autocast_ctx():
            net(x, None, None, [], False, False, "saddle_balanced")
        sync(device)
        fine.enabled = False
        f = fine.pop()
        fb = f.pop("backbone")
        fo = fb - sum(f.values())  # norms, layer-scale, rope, reshape, hook overhead
        for k in ("patch_embed", "attn_local", "attn_global", "mlp"):
            t[k] = t["backbone"] * f.get(k, 0.0) / fb      # scale shares to the coarse backbone time
        t["backbone_other"] = t["backbone"] * fo / fb

        t0 = time.perf_counter()
        model._convert_to_prediction(raw)  # moves to CPU / numpy
        t["postprocess"] = (time.perf_counter() - t0) * 1e3
        t["e2e"] = t["preprocess"] + t["h2d"] + fwd + t["postprocess"]
        return t, x

    # ---- warmup (Lab 1: kernels compile / caches fill on first calls) ----
    print(f"[run] warmup x{args.warmup}")
    for _, p in (batches * args.warmup)[: args.warmup]:
        _, x = run_one(p)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ---- timed ----
    for bi, (scene, p) in enumerate(batches):
        t, x = run_one(p)
        t["scene"] = scene
        rows.append(t)
        print(f"  [{bi+1}/{len(batches)}] {scene:>12}  e2e={t['e2e']:.0f} ms  fwd={t['net_forward']:.0f} ms")
    peak = mem_snapshot_mb(device)

    # ---- flops ----
    coarse.detach(); fine.detach()
    if not args.no_flops:
        try:
            flops = count_flops(net, x, autocast_ctx)
        except Exception as e:  # FLOP counting is best-effort
            print(f"[flops] skipped: {e}")

    # ---- op-level profile (Lab 1 style) ----
    if args.op_profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
        with profile(activities=acts, record_shapes=False) as prof:
            for _ in range(3):
                with torch.inference_mode(), autocast_ctx():
                    net(x, None, None, [], False, False, "saddle_balanced")
                sync(device)
        key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
        table = prof.key_averages().table(sort_by=key, row_limit=25)
        print(table)
        (args.out).mkdir(parents=True, exist_ok=True)
        (args.out / "op_profile.txt").write_text(table)

    # ---- aggregate ----
    keys = ["preprocess", "h2d", "patch_embed", "attn_local", "attn_global", "mlp", "backbone",
            "backbone_other", "head", "cam_dec", "net_forward", "postprocess", "e2e"]
    stats = {}
    for k in keys:
        v = np.array([r.get(k, 0.0) for r in rows])
        stats[k] = dict(mean=float(v.mean()), std=float(v.std()), p50=float(np.median(v)))
    s = {k: v["mean"] for k, v in stats.items()}
    s["model_other"] = s["net_forward"] - s["backbone"] - s["head"] - s["cam_dec"]
    e2e = s["e2e"]

    order = ["preprocess", "h2d", "patch_embed", "attn_local", "attn_global", "mlp", "backbone_other",
             "head", "cam_dec", "model_other", "postprocess"]
    print("\n" + "=" * 64)
    print(f"DA3 profile | {device} {dtype} | input {shape} | {len(rows)} batches")
    print("=" * 64)
    print(f"{'stage':<16}{'mean ms':>10}{'% e2e':>9}{'% net':>9}")
    for k in order:
        pn = 100 * s[k] / s["net_forward"] if k not in ("preprocess", "h2d", "postprocess") else float("nan")
        print(f"{k:<16}{s[k]:>10.1f}{100*s[k]/e2e:>8.1f}%{pn:>8.1f}%")
    print(f"{'e2e':<16}{e2e:>10.1f}")
    print(f"{'backbone (sum)':<16}{s['backbone']:>10.1f}{100*s['backbone']/e2e:>8.1f}%{100*s['backbone']/s['net_forward']:>8.1f}%")
    n_img = shape[1]
    print(f"throughput: {n_img / (e2e/1e3):.2f} img/s (e2e), {n_img / (s['net_forward']/1e3):.2f} img/s (net only)")
    print(f"memory ({'peak' if device.type=='cuda' else 'approx'}): {peak:.0f} MB")
    if flops:
        top = {k: v for k, v in flops.items() if k.count(".") <= 1}
        print("GFLOPs: " + ", ".join(f"{k}={v:.0f}" for k, v in sorted(top.items(), key=lambda kv: -kv[1])[:6]))

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{device.type}_{dtype}_v{args.views}"
    (args.out / f"profile_{tag}.json").write_text(json.dumps(dict(
        device=str(device), dtype=dtype, input_shape=shape, params_M=params, peak_mem_MB=peak,
        stage_mean_ms=s, stage_stats=stats, gflops=flops, per_batch=rows), indent=2))
    print(f"[out] {args.out}/profile_{tag}.json")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        vals = [s[k] for k in order]
        ax.barh(order[::-1], vals[::-1])
        ax.set_xlabel("ms per forward (mean)"); ax.set_title(f"DA3 stage latency — {device.type}/{dtype}, {n_img} views")
        fig.tight_layout(); fig.savefig(args.out / f"stages_{tag}.png", dpi=150)
    except Exception as e:
        print(f"[plot] skipped: {e}")


if __name__ == "__main__":
    main()
