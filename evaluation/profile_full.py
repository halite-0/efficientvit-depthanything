"""CPU latency sweep: the original DA3-GIANT teacher, and every student (encoder unchanged, fp32), each with the
original depth head and with the optimized head variants. Only the decoder (depth head) is optimized.

Per view count N (frames 0..N-1 of scene 400, like latency.py), one row per model:
  DA3-GIANT   the original teacher encoder (fp32)
  students    random weights (speed doesn't depend on them); only the encoder differs from the teacher's run
Head variants (the name lists what is changed; fp32 = your current head, unchanged):
  fp32, fp32_channels_last, bf16, bf16_channels_last, fp32_compile, bf16_channels_last_compile
(bf16 = bf16 autocast, channels_last = channels-last memory layout, compile = torch.compile; see profile_heads.py)

The head is the same frozen module for every model, so, as in latency.py, it is timed once per input and added to each
encoder's time.

Columns of a row (H = head variant; times in ms for one pass over the N views):
  encoder_ms                     the model's own encoder (the teacher's, or the student's)
  head_H_ms                      the head variant's time (the same in every row of one view count)
  total_head_H_ms                encoder_ms + head_H_ms;  total_head_fp32_ms is the original latency test
  speedup_vs_own_fp32_head__head_H   total_head_fp32_ms / total_head_H_ms, for the same model
  speedup_vs_teacher__head_H     the teacher's total_head_fp32_ms / this total
  depth_rel_diff_max_head_H      largest relative difference of the head's depth from the fp32 head

    PYTHONPATH=. python -m evaluation.profile_full --data-root /path/to/ase_400_409 --threads 8
"""
import argparse
import statistics
import time
from pathlib import Path

import torch

from evaluation.profile_heads import TRUNKS, VARIANTS as HEAD_VARIANTS, build_heads, timed


def time_variants(fns: dict, warmup: int, runs: int):
    """Median ms per variant over `runs` repeats after `warmup`, plus each variant's last result. The order alternates each
    repeat, so slow drift (frequency, neighbours) doesn't favour one variant."""
    ms, results = {k: [] for k in fns}, {}
    for rep in range(warmup + runs):
        for k in (list(fns) if rep % 2 == 0 else list(fns)[::-1]):
            results[k], t = timed(lambda: fns[k]())
            if rep >= warmup:
                ms[k].append(t)
    return {k: statistics.median(v) for k, v in ms.items()}, results


def build_student_models(trunks: list[str]) -> dict:
    """One random-weight, reparameterized student per trunk (the encoder is not optimized)."""
    from train.adapter import build_student
    students = {}
    for trunk in trunks:
        torch.manual_seed(0)
        student = build_student(trunk, teacher_dim=1536, pretrained_encoder=False).eval().reparameterize()
        for p in student.parameters():
            p.requires_grad_(False)
        students[trunk] = student
    return students


@torch.no_grad()
def sweep(net, heads: dict, students: dict, images: torch.Tensor, views: list[int], base: dict, with_teacher: bool,
          teacher_name: str) -> list[dict]:
    from train.teacher import features, head_depth

    height, width = images.shape[-2:]
    head_ref = list(heads)[0]                      # "fp32", the current head
    rows = []
    for n in views:
        x = images[:n][None]
        runs, warmup = (5 if n <= 4 else 3), (2 if n <= 2 else 1)
        info = {**base, "views": n, "runs": runs}

        teacher_total = None
        if with_teacher:
            t_ms, t_out = time_variants({"teacher": lambda: features(net, x)}, warmup, runs)
            feats, encoder_ms = t_out["teacher"], {teacher_name: t_ms["teacher"]}
        else:
            feats = [(p.float(), c.float()) for p, c in next(iter(students.values()))(x)[0]]
            encoder_ms = {}

        def run_head(v):
            net.head = heads[v]
            return head_depth(net, feats, height, width)
        head_ms, head_out = time_variants({v: (lambda v=v: run_head(v)) for v in heads}, warmup, runs)
        del feats
        diff = {}
        for v in heads:
            rel = (head_out[v] - head_out[head_ref]).abs() / head_out[head_ref].abs().clamp_min(1e-6)
            diff[f"depth_rel_diff_max_head_{v}"] = f"{rel.max().item():.1e}"
        head_cols = {f"head_{v}_ms": round(m, 1) for v, m in head_ms.items()} | diff

        for trunk, student in students.items():
            s_ms, _ = time_variants({"student": lambda: student(x)[0]}, warmup, runs)
            encoder_ms[trunk] = s_ms["student"]

        for model, enc in encoder_ms.items():
            totals = {v: enc + m for v, m in head_ms.items()}
            row = {"model": model, **info, "encoder_ms": round(enc, 1), **head_cols}
            if model == teacher_name:
                teacher_total = totals[head_ref]
            for v, t in totals.items():
                row[f"total_head_{v}_ms"] = round(t, 1)
                row[f"speedup_vs_own_fp32_head__head_{v}"] = round(totals[head_ref] / t, 2)
                if teacher_total is not None:
                    row[f"speedup_vs_teacher__head_{v}"] = round(teacher_total / t, 2)
            rows.append(row)
            print(f"{n:2d} views  {model:16s} encoder {enc / 1000:7.2f} s | total with head " +
                  ", ".join(f"{v} {t / 1000:.2f} s" for v, t in totals.items()), flush=True)
        print(f"{n:2d} views  head alone: " + ", ".join(f"{v} {m / 1000:.2f} s" for v, m in head_ms.items()), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="folder with the scene folders (400..409)")
    parser.add_argument("--trunks", nargs="+", default=TRUNKS, choices=TRUNKS)
    parser.add_argument("--head-variants", nargs="+", default=["fp32", "bf16_channels_last"], choices=HEAD_VARIANTS,
                        help="must start with fp32 (the current head, unchanged)")
    parser.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--sweep-scene", type=int, default=400)
    parser.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    parser.add_argument("--no-teacher", action="store_true", help="skip timing the DA3-GIANT encoder")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--csv", type=Path, default=Path("results/latency_full_profile.csv"))
    args = parser.parse_args()
    if args.head_variants[0] != "fp32":
        parser.error("--head-variants must start with fp32 (the unchanged head)")

    from evaluation.common import TestSet, cpu_name, upsert_csv
    from train.teacher import load_teacher

    torch.set_num_threads(args.threads)
    net = load_teacher(args.teacher, torch.device("cpu"))
    heads = build_heads(net.head, args.head_variants)
    students = build_student_models(args.trunks)
    views = sorted(set(args.views))
    images, _ = TestSet(args.data_root, [args.sweep_scene], max(views)).scene_frames(args.sweep_scene)
    base = {"hardware": cpu_name(), "device": "cpu", "threads": torch.get_num_threads(), "torch": torch.__version__,
            "date": time.strftime("%Y-%m-%d"), "input": f"scene {args.sweep_scene}, frames 0..N-1",
            "weights": "random students", "statistic": "median",
            "variants": "head only: fp32=unchanged; *_channels_last=channels-last memory layout; bf16=bf16 autocast; "
                        "*_compile=torch.compile. Encoders are never changed (fp32)"}
    print(f"{base['hardware']} | {base['threads']} threads | torch {base['torch']} | head variants {args.head_variants}",
          flush=True)
    rows = sweep(net, heads, students, images, views, base, not args.no_teacher, args.teacher.split("/")[-1])
    upsert_csv(args.csv, rows, ("model", "hardware", "threads", "torch", "views"))


if __name__ == "__main__":
    main()
