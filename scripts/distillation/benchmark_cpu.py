#!/usr/bin/env python3
"""CPU latency / memory benchmark: DA3-GIANT vs distilled TinyViT-DA3 (same head).

Run each model in its own process so peak RSS is meaningful:
    python scripts/distillation/benchmark_cpu.py --which student --model <standalone.pt>
    python scripts/distillation/benchmark_cpu.py --which teacher
Appends one JSON line per run to --out-jsonl.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import torch

import kd_utils as K


class Timer:
    """Accumulates wall time spent inside a module via forward hooks."""

    def __init__(self, module):
        self.total, self._t = 0.0, 0.0
        module.register_forward_pre_hook(lambda *a: setattr(self, "_t", time.perf_counter()))
        module.register_forward_hook(lambda *a: setattr(self, "total", self.total + time.perf_counter() - self._t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["teacher", "student"], required=True)
    p.add_argument("--model", default="", help="standalone student file (for --which student)")
    p.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--res", type=int, default=504, help="square input, multiple of 14")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out-jsonl", default="results/benchmarks/cpu_benchmark.jsonl")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.which == "teacher":
        net = K.load_teacher(args.teacher, "cpu").model
    else:
        from standalone import load_standalone
        net, _ = load_standalone(args.model)
    net.eval()
    t_bb, t_head = Timer(net.backbone), Timer(net.head)
    x = torch.randn(1, args.views, 3, args.res, args.res)

    times = []
    with torch.inference_mode():
        for i in range(args.warmup + args.repeats):
            if i == args.warmup:
                t_bb.total = t_head.total = 0.0
            t = time.perf_counter()
            net(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
            if i >= args.warmup:
                times.append(time.perf_counter() - t)

    rec = {
        "which": args.which, "views": args.views, "res": args.res,
        "threads": torch.get_num_threads(),
        "median_ms": statistics.median(times) * 1000,
        "mean_ms": statistics.mean(times) * 1000,
        "backbone_ms": t_bb.total / args.repeats * 1000,
        "head_ms": t_head.total / args.repeats * 1000,
        "per_view_ms": statistics.median(times) * 1000 / args.views,
        "backbone_params_M": K.count_params(net.backbone) / 1e6,
        "total_params_M": K.count_params(net) / 1e6,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,  # Linux: KB
    }
    print(json.dumps(rec, indent=2))
    out = Path(args.out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
