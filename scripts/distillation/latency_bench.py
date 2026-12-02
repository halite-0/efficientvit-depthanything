#!/usr/bin/env python3
"""End-to-end CPU latency on real ASE frames, multi-view: first N images of each scene.

For every scene in the manifest and every N in --views (default 1 2 4 8 16), the first N frames
of that scene are processed together as ONE multi-view input, at --res x --res (default 700).
Timed per scene, wall clock:
    load_ms        read N JPEGs from the scene ZIP + decode
    preprocess_ms  DA3's own InputProcessor (resize to 700x700, ImageNet normalisation)
    forward_ms     model forward pass (backbone + head [+ camera decoder]), torch.inference_mode
    e2e_ms         load + preprocess + forward          <- the "end-to-end latency"
    backbone_ms / head_ms   split of forward_ms (forward hooks)
One process per model (so peak memory is that model's). Writes one CSV row per (model, N, scene)
to --out-csv; `--summarize` then builds the table + figure from all CSVs in the folder.

    python scripts/distillation/latency_bench.py --which student \
        --model results/distill/tinyvit_da3giant/tinyvit_da3_standalone.pt
    python scripts/distillation/latency_bench.py --which teacher
    python scripts/distillation/latency_bench.py --summarize
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import resource
import statistics
import time
import zipfile
from pathlib import Path

OUT_DIR = Path("results/benchmarks/latency_cpu")


class Timer:
    def __init__(self, module):
        self.total, self._t = 0.0, 0.0
        module.register_forward_pre_hook(lambda *a: setattr(self, "_t", time.perf_counter()))
        module.register_forward_hook(lambda *a: setattr(self, "total", self.total + time.perf_counter() - self._t))


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "cpu"


def run_bench(a):
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    from PIL import Image
    import kd_utils as K
    from depth_anything_3.utils.io.input_processor import InputProcessor

    if a.which == "teacher":
        net = K.load_teacher(a.teacher, "cpu").model
        name = "da3_giant"
    else:
        from standalone import load_standalone
        net, _ = load_standalone(a.model)
        name = a.name
    net.eval()
    if not a.full_head:
        K.make_head_depth_only(net.head)
    t_bb, t_head = Timer(net.backbone), Timer(net.head)
    proc = InputProcessor()

    rows_m = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    if a.scenes:
        rows_m = rows_m[:a.scenes]
    print(f"{name}: {len(rows_m)} scenes, views {a.views}, {a.res}x{a.res}, {torch.get_num_threads()} threads, "
          f"{'full' if a.full_head else 'depth-only'} head, CPU: {cpu_name()}", flush=True)

    def one(row, n):
        frames = row.get("all_frames") or row["frames"]
        if len(frames) < n:
            return None
        t0 = time.perf_counter()
        with zipfile.ZipFile(row["archive"]) as zf:
            imgs = [Image.open(io.BytesIO(zf.read(m))).convert("RGB") for m in frames[:n]]
        t1 = time.perf_counter()
        x, _, _ = proc(imgs, None, None, a.res, "upper_bound_resize", num_workers=1, sequential=True)
        x = x.float()[None]
        t2 = time.perf_counter()
        t_bb.total = t_head.total = 0.0
        with torch.inference_mode():
            net(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
        t3 = time.perf_counter()
        return {"load_ms": (t1 - t0) * 1e3, "preprocess_ms": (t2 - t1) * 1e3, "forward_ms": (t3 - t2) * 1e3,
                "e2e_ms": (t3 - t0) * 1e3, "backbone_ms": t_bb.total * 1e3, "head_ms": t_head.total * 1e3,
                "input_hw": f"{x.shape[-2]}x{x.shape[-1]}"}

    out_csv = Path(a.out_csv or OUT_DIR / f"{name}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fresh = not out_csv.exists()
    fields = ["model", "views", "scene_id", "res", "input_hw", "threads", "head", "load_ms", "preprocess_ms",
              "forward_ms", "e2e_ms", "per_image_ms", "backbone_ms", "head_ms", "peak_rss_gb", "cpu"]
    with out_csv.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if fresh:
            w.writeheader()
        for n in a.views:
            for _ in range(a.warmup):  # warm-up on the first scene, not recorded
                one(rows_m[0], n)
            for row in rows_m:
                r = one(row, n)
                if r is None:
                    print(f"  scene {row['scene_id']}: fewer than {n} frames, skipped")
                    continue
                r.update({"model": name, "views": n, "scene_id": row["scene_id"], "res": a.res,
                          "threads": torch.get_num_threads(), "head": "full" if a.full_head else "depth-only",
                          "per_image_ms": r["e2e_ms"] / n, "cpu": cpu_name(),
                          "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6})
                w.writerow(r)
                fh.flush()
                print(f"  N={n:2d} scene {row['scene_id']}: e2e {r['e2e_ms']:8.0f} ms "
                      f"(load {r['load_ms']:.0f}, prep {r['preprocess_ms']:.0f}, fwd {r['forward_ms']:.0f}: "
                      f"backbone {r['backbone_ms']:.0f}, head {r['head_ms']:.0f})", flush=True)
    print(f"wrote {out_csv}")


def summarize(a):
    rows = []
    for f in sorted(Path(a.out_dir).glob("*.csv")):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit(f"no CSVs in {a.out_dir}")
    models = sorted({r["model"] for r in rows}, key=lambda m: (m != "da3_giant", m))
    views = sorted({int(r["views"]) for r in rows})
    med = lambda m, n, k: statistics.median(  # noqa: E731
        [float(r[k]) for r in rows if r["model"] == m and int(r["views"]) == n] or [float("nan")])
    count = lambda m, n: sum(1 for r in rows if r["model"] == m and int(r["views"]) == n)  # noqa: E731

    lines = ["# CPU end-to-end latency (median over scenes)", "",
             f"{rows[0]['res']}x{rows[0]['res']} input, {rows[0]['threads']} threads, {rows[0]['head']} head, "
             f"CPU: {rows[0]['cpu']}. End-to-end = load + preprocess + forward; first N frames of each scene "
             "processed as one multi-view input.", "",
             "| model | N images | scenes | e2e (ms) | per image (ms) | forward (ms) | backbone (ms) | head (ms) | "
             "load + prep (ms) | peak RSS (GB) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for n in views:
            if not count(m, n):
                continue
            lines.append(f"| {m} | {n} | {count(m, n)} | {med(m, n, 'e2e_ms'):,.0f} | {med(m, n, 'per_image_ms'):,.0f} | "
                         f"{med(m, n, 'forward_ms'):,.0f} | {med(m, n, 'backbone_ms'):,.0f} | {med(m, n, 'head_ms'):,.0f} | "
                         f"{med(m, n, 'load_ms') + med(m, n, 'preprocess_ms'):,.0f} | {med(m, n, 'peak_rss_gb'):.1f} |")
    if "da3_giant" in models:
        lines += ["", "| model | " + " | ".join(f"N={n}" for n in views) + " |",
                  "|---|" + "---|" * len(views)]
        for m in models:
            if m == "da3_giant":
                continue
            sp = [med("da3_giant", n, "e2e_ms") / med(m, n, "e2e_ms") if count(m, n) and count("da3_giant", n)
                  else float("nan") for n in views]
            lines.append(f"| {m} speedup vs DA3-GIANT (e2e) | " + " | ".join(f"{s:.1f}×" for s in sp) + " |")
    out = Path(a.out_dir)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for m in models:
            ns = [n for n in views if count(m, n)]
            c = "#8c8c8c" if m == "da3_giant" else None
            ax[0].plot(ns, [med(m, n, "e2e_ms") / 1000 for n in ns], "o-", color=c, label=m)
            ax[1].plot(ns, [med(m, n, "per_image_ms") / 1000 for n in ns], "o-", color=c, label=m)
        for x, t in zip(ax, ("end-to-end latency per scene (s)", "per image (s)")):
            x.set_xscale("log", base=2)
            x.set_yscale("log")
            x.set_xticks(views, [str(v) for v in views])
            x.set_xlabel("images per scene (N, processed together)")
            x.set_title(t)
            x.grid(alpha=0.3)
        ax[0].legend()
        fig.suptitle(f"CPU, {rows[0]['threads']} threads, {rows[0]['res']}x{rows[0]['res']}, median over scenes")
        fig.tight_layout()
        fig.savefig(out / "latency_vs_views.png", dpi=150)
    except ImportError:
        pass
    print(f"\nwrote {out}/summary.md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--which", choices=["teacher", "student"])
    p.add_argument("--model", default="", help="standalone student file (evaluate.py --export)")
    p.add_argument("--name", default="tinyvit")
    p.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    p.add_argument("--manifest", default="data/distillation/ase_holdout400/test.jsonl")
    p.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--res", type=int, default=700)
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--scenes", type=int, default=0, help="first K scenes only (0 = all)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--full-head", action="store_true", help="keep the ray branch (default: depth-only)")
    p.add_argument("--out-csv", default="")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.summarize:
        return summarize(a)
    if not a.which:
        p.error("--which is required (or --summarize)")
    run_bench(a)


if __name__ == "__main__":
    main()
