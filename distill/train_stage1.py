"""Stage 1: distill DA3's backbone features into a RepViT student (EfficientViT-SAM recipe, L2 on features).

The teacher (frozen DA3) runs online on each batch of single images; the student must reproduce, for each of
DA3's 4 output layers, the patch tokens (what the DPT head reads) and the camera/cls token (what the pose head reads).

  python -m distill.train_stage1 --data-root /home/joycequ/dataset/aria --out runs/s1 \
      --buckets 700x700 504x504 672x672 c700x504 c504x700 --tokens-per-batch 20000 --steps 20000

Run from the repo root. Resumable: re-run the same command and it continues from <out>/last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Depth-Anything-3" / "src"))

from distill.data import BucketBatchSampler, FrameDataset, list_frames  # noqa: E402
from distill.models import RepViTStudent, backbone_spec, depth_agreement, load_da3, teacher_features  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rgb-glob", default="rgb/*.jpg")
    ap.add_argument("--frame-stride", type=int, default=10, help="take every Nth frame of each scene")
    ap.add_argument("--split-file", type=str, default=None,
                    help="JSON from make_split.py; train on its 'train' scenes, depth sanity check on its 'val' scenes")
    ap.add_argument("--val-images", type=int, default=8, help="frames from held-out val scenes for the depth check")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--overfit", type=int, default=0, help="sanity test: train on the first N images only")
    ap.add_argument("--buckets", nargs="+", default=["max", "504x504"],
                    help="'HxW' = resize-down, 'cHxW' = native-scale crop, 'max' = largest 14-multiple <= frame. "
                         "Always clamped to the native frame (no upsampling).")
    ap.add_argument("--tokens-per-batch", type=int, default=20000, help="~constant tokens per step (DA3 sec 3.4)")
    ap.add_argument("--teacher", default="depth-anything/DA3-LARGE", help="HF id or local dir")
    ap.add_argument("--teacher-name", default="da3-large")
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    ap.add_argument("--student", default="repvit_m1_5")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--loss", choices=["mse", "rel"], default="mse",
                    help="mse = plain L2 (paper). rel = per-layer MSE / teacher variance (balances layers)")
    ap.add_argument("--cam-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--epochs", type=float, default=None,
                    help="overrides --steps: steps = epochs * n_images / mean images per step (an epoch = n_images images)")
    ap.add_argument("--views", type=int, default=1, help="views per sample (same scene); >1 needs --xview")
    ap.add_argument("--xview", action="store_true", help="student gets a cross-view attention block")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--depth-every", type=int, default=1000, help="training-set depth-agreement sanity check; 0=off")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def feature_loss(s_feats, t_feats, kind: str, cam_weight: float):
    """Returns total loss and per-layer dict of metrics (mse, cosine)."""
    total, stats = 0.0, {}
    for i, ((sp, sc), (tp, tc)) in enumerate(zip(s_feats, t_feats)):
        sp, sc, tp, tc = sp.float(), sc.float(), tp.float(), tc.float()
        mse_p, mse_c = F.mse_loss(sp, tp), F.mse_loss(sc, tc)
        if kind == "rel":
            lp, lc = mse_p / (tp.var() + 1e-6), mse_c / (tc.var() + 1e-6)
        else:
            lp, lc = mse_p, mse_c
        total = total + lp + cam_weight * lc
        with torch.no_grad():
            stats[f"L{i}/mse"] = mse_p.item()
            stats[f"L{i}/cam_mse"] = mse_c.item()
            stats[f"L{i}/cos"] = F.cosine_similarity(sp, tp, dim=-1).mean().item()
            stats[f"L{i}/t_var"] = tp.var().item()
    return total, stats


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    a.out.mkdir(parents=True, exist_ok=True)

    split = json.load(open(a.split_file)) if a.split_file else None
    files = list_frames(a.data_root, a.frame_stride, a.max_images, a.rgb_glob, scenes=split["train"] if split else None)
    if a.overfit:
        files = files[: a.overfit]
    w0, h0 = Image.open(files[0]).size
    print(f"[data] {len(files)} images (stride {a.frame_stride}); native frame {h0}x{w0}")

    assert a.views == 1 or a.xview, "--views > 1 without --xview would just train per-view on multi-view batches"
    ds = FrameDataset(files, a.buckets, train=not a.overfit, views=a.views)

    # resume point
    ckpt_path = a.out / "last.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu") if ckpt_path.exists() else None
    start = ckpt["step"] if ckpt else 0

    sampler = BucketBatchSampler(len(files), a.buckets, (h0, w0), a.tokens_per_batch, a.seed, start_step=start,
                                views=a.views)
    if a.epochs:
        a.steps = math.ceil(a.epochs * len(files) / sampler.mean_images_per_step)
        print(f"[steps] {a.epochs} epochs x {len(files)} images / {sampler.mean_images_per_step:.2f} images/step = {a.steps} steps")
    for b, (hw, bs) in enumerate(zip(sampler.shapes, sampler.bucket_bs)):
        print(f"[bucket {b}] {a.buckets[b]:>8} -> {hw[0]}x{hw[1]}  tokens={hw[0]//14*(hw[1]//14)}  batch={bs}")
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=dev.type == "cuda",
                    persistent_workers=a.workers > 0)

    net = load_da3(a.teacher, dev, a.random_teacher, a.teacher_name)
    spec = backbone_spec(net)
    student = RepViTStudent(spec["out_dim"], spec["n_layers"], a.student, not a.no_pretrained, a.dim, xview=a.xview).to(dev)
    n_s = sum(p.numel() for p in student.parameters()) / 1e6
    n_t = sum(p.numel() for p in net.backbone.parameters()) / 1e6
    print(f"[model] teacher backbone {n_t:.1f}M params, student {n_s:.1f}M params, out_dim {spec['out_dim']}")

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    if ckpt:
        student.load_state_dict(ckpt["student"]); opt.load_state_dict(ckpt["opt"])
        print(f"[resume] from step {start}")

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return 0.5 * a.lr * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    # fixed batch for the depth sanity check (deterministic center crop at the first bucket)
    fixed = None
    if a.depth_every:
        if split:  # held-out: frames spread evenly over the val scenes
            vfiles = list_frames(a.data_root, a.frame_stride, a.val_images, a.rgb_glob, scenes=split["val"])
        else:
            vfiles = files[: min(2, len(files))]
        fds = FrameDataset(vfiles, a.buckets[:1], train=False)
        fixed = torch.stack([fds[(i, 0)] for i in range(len(fds))]).to(dev)
        fixed_mv = None
        if a.views > 1:  # multi-view check: groups of `views` frames of one scene, teacher also run multi-view
            mv_files = vfiles if split else files
            fds_mv = FrameDataset(mv_files, a.buckets[:1], train=False, views=a.views)
            fixed_mv = torch.stack([fds_mv[(i, 0)] for i in range(0, len(fds_mv), max(1, len(fds_mv) // 4))][:4]).to(dev)

    log = open(a.out / "log.jsonl", "a")
    student.train()
    t0, step, seen_stats = time.time(), start, False
    for x in dl:
        if step >= a.steps:
            break
        x = x.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.no_grad(), torch.autocast(**amp):
            tf = teacher_features(net, x)
        with torch.autocast(**amp):
            sf = student.encode(x.flatten(0, 1), views=a.views) if x.ndim == 5 else student.encode(x)
        loss, st = feature_loss(sf, tf, a.loss, a.cam_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), a.clip)
        opt.step()
        step += 1

        if not seen_stats:
            seen_stats = True
            print("[teacher feature variance per layer] " + ", ".join(f"L{i}={st[f'L{i}/t_var']:.3g}" for i in range(spec['n_layers'])))
        if step % a.log_every == 0 or step == 1:
            rec = dict(step=step, loss=loss.item(), lr=lr_at(step), grad_norm=float(gn), shape=list(x.shape[-2:]),
                       bs=x.shape[0] * a.views, sec=time.time() - t0, **st)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:6d} loss {loss.item():.4f} cos(L3) {st['L3/cos']:.3f} {x.shape[-2]}x{x.shape[-1]} "
                  f"bs{x.shape[0] * a.views} {(time.time()-t0)/(step-start):.2f}s/it")
        if a.depth_every and step % a.depth_every == 0:
            student.eval()
            with torch.autocast(**amp):
                d = depth_agreement(net, student, fixed)
            student.train()
            tag = "VAL scenes, held-out" if split else "TRAIN images, not held-out"
            print(f"[depth sanity, {tag}] step {step}: {d}")
            rec = dict(step=step, depth_sanity=d, held_out=bool(split))
            if fixed_mv is not None:
                student.eval()
                with torch.autocast(**amp):
                    rec["depth_sanity_mv"] = depth_agreement(net, student, fixed_mv)
                student.train()
                print(f"[depth sanity MULTI-VIEW x{a.views}] step {step}: {rec['depth_sanity_mv']}")
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(student=student.state_dict(), opt=opt.state_dict(), step=step, args=vars(a) | {"data_root": str(a.data_root), "out": str(a.out)}),
                       ckpt_path.with_suffix(".tmp"))
            ckpt_path.with_suffix(".tmp").replace(ckpt_path)
    print("[done]")


if __name__ == "__main__":
    main()
