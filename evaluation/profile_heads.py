"""Profile the depth head on every student encoder, in one process, one variant at a time.

Head variants (all start from the same DA3 head weights; the name lists what is changed):
  fp32                        your current head, unchanged (fp32, contiguous memory)
  fp32_channels_last          fp32, channels-last memory layout
  bf16                        bf16, contiguous memory
  bf16_channels_last          bf16 and channels-last
  fp32_compile                fp32 head + torch.compile
  bf16_channels_last_compile  bf16 and channels-last + torch.compile
The first call of a compiled variant compiles (10-40 s); it falls in the warmup and isn't timed.

DA3 is loaded once and its encoder never runs. Students use random weights (speed doesn't depend on them). The encoder
runs once per repeat and every variant is timed on the same features, in alternating order to cancel drift.
One CSV row per student, view count and oneDNN math mode.

The oneDNN math mode can't change inside a process, so for it run this twice, the second time with
ONEDNN_DEFAULT_FPMATH_MODE=BF16 in the environment (the row's `onednn_fpmath` column records it). Give both runs the
same --ref-dir: the first run saves its baseline depth there and every later run reports its difference from it.

    PYTHONPATH=. python -m evaluation.profile_heads --data-root /path/to/ase_400_409 --threads 8
"""
import argparse
import copy
import os
import statistics
import time
from pathlib import Path

import torch

TRUNKS = ["tinyvit_21m", "repvit_m2_3", "fastvit_sa24", "efficientvit_b2"]
VARIANTS = ["fp32", "fp32_channels_last", "bf16", "bf16_channels_last", "fp32_compile", "bf16_channels_last_compile"]


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, 1000 * (time.perf_counter() - start)


def build_heads(head, names: list[str]) -> dict:
    """Head variants by name. "fp32" is the current head untouched; every other name is make_head_fast with the options it spells out."""
    from train.teacher import make_head_depth_only, make_head_fast
    heads = {}
    for name in names:
        h = copy.deepcopy(head)
        if name.removesuffix("_compile") == "fp32":
            make_head_depth_only(h)
            if name.endswith("_compile"):
                h = torch.compile(h)
        else:
            make_head_fast(h, bf16=name.startswith("bf16"), channels_last="channels_last" in name,
                           compile=name.endswith("_compile"))
        heads[name] = h
    return heads


@torch.no_grad()
def profile(net, heads: dict, trunks: list[str], images: torch.Tensor, views: list[int], base: dict,
            ref_dir: Path | None = None) -> list[dict]:
    """images [N, 3, H, W]. heads: variant name -> head. Returns one row per (trunk, views)."""
    from train.adapter import build_student
    from train.teacher import head_depth

    height, width = images.shape[-2:]
    ref_name = list(heads)[0]                      # the first variant is the baseline for the speedups
    rows = []
    for trunk in trunks:
        torch.manual_seed(0)
        student = build_student(trunk, teacher_dim=1536, pretrained_encoder=False).eval().reparameterize()
        for p in student.parameters():
            p.requires_grad_(False)
        for n in views:
            x = images[:n][None]
            runs, warmup = (5 if n <= 4 else 3), (2 if n <= 2 else 1)
            enc, head_ms, outs = [], {v: [] for v in heads}, {}
            for rep in range(warmup + runs):
                feats, enc_ms = timed(lambda: student(x)[0])
                order = list(heads) if rep % 2 == 0 else list(heads)[::-1]
                for v in order:
                    net.head = heads[v]
                    outs[v], ms = timed(lambda: head_depth(net, feats, height, width))
                    if rep >= warmup:
                        head_ms[v].append(ms)
                if rep >= warmup:
                    enc.append(enc_ms)
            med = {v: statistics.median(m) for v, m in head_ms.items()}
            e = statistics.median(enc)
            row = {"trunk": trunk, "views": n, **base, "runs": runs, "encoder_ms": round(e, 1)}
            reference = outs[ref_name]
            if ref_dir is not None:                # compare with the first run's baseline, not this process's
                ref_file = ref_dir / f"{trunk}_{n}views.pt"
                if ref_file.exists():
                    reference = torch.load(ref_file)
                else:
                    ref_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(reference, ref_file)
            for v in heads:
                row[f"head_{v}_ms"] = round(med[v], 1)
                row[f"total_{v}_ms"] = round(e + med[v], 1)
                if v != ref_name:
                    row[f"head_speedup_{v}"] = round(med[ref_name] / med[v], 2)
                    row[f"total_speedup_{v}"] = round((e + med[ref_name]) / (e + med[v]), 2)
                rel = (outs[v] - reference).abs() / reference.abs().clamp_min(1e-6)
                row[f"depth_rel_diff_mean_{v}"], row[f"depth_rel_diff_max_{v}"] = f"{rel.mean().item():.1e}", f"{rel.max().item():.1e}"
            rows.append(row)
            print(f"{trunk:16s} {n:2d} views: encoder {e / 1000:.2f} s, " +
                  ", ".join(f"{v} {med[v] / 1000:.2f} s" for v in heads), flush=True)
        del student
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="folder with the scene folders (400..409)")
    parser.add_argument("--trunks", nargs="+", default=TRUNKS, choices=TRUNKS)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS,
                        help="the first one is the baseline for the speedups")
    parser.add_argument("--views", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--scene", type=int, default=400)
    parser.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--csv", type=Path, default=Path("results/head_profile.csv"))
    parser.add_argument("--ref-dir", type=Path, help="shared by runs with different oneDNN modes, see above")
    args = parser.parse_args()

    from evaluation.common import TestSet, cpu_name, upsert_csv
    from train.teacher import load_teacher

    torch.set_num_threads(args.threads)
    net = load_teacher(args.teacher, torch.device("cpu"))
    heads = build_heads(net.head, args.variants)
    base = {"hardware": cpu_name(), "threads": torch.get_num_threads(), "torch": torch.__version__,
            "date": time.strftime("%Y-%m-%d"), "weights": "random students",
            "onednn_fpmath": os.environ.get("ONEDNN_DEFAULT_FPMATH_MODE") or "default",
            "variants": "fp32=current head unchanged; *_channels_last=channels-last memory layout; bf16=bf16 autocast; "
                        "*_compile=torch.compile"}
    print(f"{base['hardware']} | {base['threads']} threads | torch {base['torch']} | "
          f"oneDNN fpmath {base['onednn_fpmath']}", flush=True)

    images, _ = TestSet(args.data_root, [args.scene], max(args.views)).scene_frames(args.scene)
    rows = profile(net, heads, args.trunks, images, sorted(set(args.views)), base, args.ref_dir)
    upsert_csv(args.csv, rows, ("trunk", "views", "hardware", "threads", "torch", "onednn_fpmath"))


if __name__ == "__main__":
    main()
