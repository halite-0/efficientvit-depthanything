"""Standardized stage-1 feature distillation: a frozen DA3 teacher (default DA3-GIANT) -> any student that follows the contract in
train/students/__init__.py. Same data, loss, optimizer and schedule for every student.

  python -m train.train --student repvit --out runs/repvit            # auto-resumes from <out>/last.pt
  python -m train.train --student repvit --student-kwargs '{"pretrained_encoder": false, "trunk_res": 224}' --teacher depth-anything/DA3-LARGE \
      --size 224 --cam-weight 0 --max-steps 30 --workers 2 --device cpu --out /tmp/x      # CPU smoke test (~2 min, no GPU needed)

Recipe: 20 epochs; one step = one scene window = 4 views (batch of 1 scene); AdamW lr 3e-4, weight decay 0.01, betas (0.9, 0.999); linear
warmup over the first epoch, then cosine decay to 2% of the peak lr; grad clip 1.0; bf16 autocast on GPU; optional same-flip augmentation.
Loss: train/losses.py. Each epoch ends with a validation pass (loss on the 20 val scenes + depth agreement with the teacher on a few windows).
Files in --out: args.json, log.jsonl (train + val records), last.pt (model + optimizer, written every --ckpt-every steps), best.pt (best val
loss, model only), final.pt (model only, when all epochs are done).
Optional stage B (--depth-start-frac 0.75): for the last 25% of the steps the loss also includes depth through DA3's frozen head (SILog + gradient
matching vs the teacher's depth); at the switch best.pt is copied to best_stageA.pt and "best" restarts. Off by default (feature loss only).
Exit code 3 = stopped by --time-budget-min with a checkpoint saved (just run the same command again to continue).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from train.data import DEFAULT_MANIFEST, ASEWindows, make_loader
from train.losses import depth_loss, feature_loss
from train.students import build_student
from train.teacher import Fp32Backbone, backbone_spec, depth, features, head_depth, load_teacher, make_head_depth_only

EXIT_TIME_BUDGET = 3


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True, help="name registered in train/students/__init__.py")
    ap.add_argument("--student-kwargs", default="{}", help="JSON dict passed to the student's build(), e.g. '{\"trunk\": \"repvit_m1_5\"}'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--data-root", type=Path, default=None, help="folder with the scene folders 0..399 (default: root_hint in the manifest)")
    ap.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    ap.add_argument("--random-teacher", default=None, help="tests only: random weights for this DA3 config, e.g. da3-small (no download)")
    ap.add_argument("--size", type=int, default=700)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=0.02, help="final lr as a fraction of the peak")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--cos-weight", type=float, default=1.0)
    ap.add_argument("--cam-weight", type=float, default=1.0)
    # optional stage B (off by default = feature loss only): from this fraction of the run on, add depth supervision through the frozen head
    ap.add_argument("--depth-start-frac", type=float, default=None,
                    help="e.g. 0.75: after 75%% of the steps the loss becomes feat_weight*feature + depth_weight*SILog + grad_weight*gradient "
                         "(depth through DA3's frozen head vs the teacher's depth). Default: feature loss only")
    ap.add_argument("--feat-weight", type=float, default=1.0)
    ap.add_argument("--depth-weight", type=float, default=1.0)
    ap.add_argument("--grad-weight", type=float, default=0.5)
    ap.add_argument("--select-by", choices=["loss", "depth_absrel"], default="loss",
                    help="what picks best.pt: the validation feature loss, or the validation depth AbsRel vs the teacher (needs --depth-windows > 0)")
    ap.add_argument("--no-flip", action="store_true", help="disable the random horizontal flip (same flip for all 4 views)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--val-windows", type=int, default=0, help="0 = all validation windows (320)")
    ap.add_argument("--depth-windows", type=int, default=16, help="validation windows also run through the depth head (0 = skip)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps in total (smoke tests)")
    ap.add_argument("--time-budget-min", type=float, default=None, help="save a checkpoint and exit with code 3 after this many minutes")
    ap.add_argument("--device", default="auto")
    return ap.parse_args(argv)


def lr_at(step: int, total: int, warmup: int, peak: float, floor_frac: float) -> float:
    """Linear warmup to the peak, then cosine decay down to floor_frac * peak at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    floor = peak * floor_frac
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * min(1.0, t)))


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(a, net, student, ds_val, device, amp):
    n = len(ds_val) if a.val_windows <= 0 else min(a.val_windows, len(ds_val))
    ds = torch.utils.data.Subset(ds_val, range(n)) if n < len(ds_val) else ds_val
    student.eval()
    sums, count, d_abs, d_d1, d_n = {}, 0, 0.0, 0.0, 0
    for i, batch in enumerate(make_loader(ds, 1, shuffle=False, workers=a.workers)):
        x = batch["images"].to(device)
        with torch.autocast(**amp):
            t = features(net, x)
            s, _ = student(x)
        loss, st = feature_loss([(p.float(), c.float()) for p, c in s], t, net.head.norm, a.cos_weight, a.cam_weight)
        for k, v in {"loss": loss.item(), **st}.items():
            sums[k] = sums.get(k, 0.0) + v
        count += 1
        if i < a.depth_windows:
            with torch.autocast(**amp):
                d_t, d_s = depth(net, x), depth(net, x, Fp32Backbone(student))
            d_abs += ((d_s - d_t).abs() / d_t.clamp(min=1e-6)).mean().item()
            d_d1 += (torch.maximum(d_s / d_t.clamp(min=1e-6), d_t / d_s.clamp(min=1e-6)) < 1.25).float().mean().item()
            d_n += 1
    student.train()
    out = {k: v / count for k, v in sums.items()}
    if d_n:
        out["depth_absrel_vs_teacher"], out["depth_delta1_vs_teacher"] = d_abs / d_n, d_d1 / d_n
    return out, count


def main(argv=None) -> int:
    a = get_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=1))

    net = load_teacher(a.teacher, device, a.random_teacher)
    out_dim, n_layers = backbone_spec(net)
    student = build_student(a.student, out_dim, n_layers, **json.loads(a.student_kwargs)).to(device).train()
    n_params = sum(p.numel() for p in student.parameters())
    print(f"teacher token width {out_dim}, {n_layers} layers | student '{a.student}': {n_params / 1e6:.2f}M parameters | device {device}", flush=True)

    ds_train = ASEWindows("train", a.manifest, a.data_root, a.size, flip=not a.no_flip)
    ds_val = ASEWindows("val", a.manifest, a.data_root, a.size, flip=False)
    spe = len(ds_train)                                         # steps per epoch: batch = 1 window
    total = a.epochs * spe
    warmup = int(a.warmup_epochs * spe)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    depth_start = None if a.depth_start_frac is None else int(a.depth_start_frac * total)    # first step of stage B (None = never)
    if depth_start is not None:
        make_head_depth_only(net.head)           # stage B needs only the depth branch; skipping the ray branch saves memory and time
        print(f"stage B (depth fine-tuning) starts at step {depth_start} ({a.depth_start_frac:.0%} of the run)", flush=True)
    if a.select_by == "depth_absrel":
        assert a.depth_windows > 0, "--select-by depth_absrel needs --depth-windows > 0"

    step, best, stage_b = 0, float("inf"), False
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["opt"])
        step, best, stage_b = ck["step"], ck.get("best", best), ck.get("stage_b", False)
        print(f"resumed from {last}: step {step} (epoch {step // spe})", flush=True)
    print(f"{spe} steps/epoch x {a.epochs} epochs = {total} steps; warmup {warmup}; peak lr {a.lr}, floor {a.lr * a.lr_floor:.1e}", flush=True)

    log = open(a.out / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n"); log.flush()

    cfg = getattr(student, "config", None)       # lets the shared adapter's load_student_checkpoint rebuild the model

    def checkpoint(path=last):
        save_atomic(dict(student=student.state_dict(), opt=opt.state_dict(), step=step, best=best, stage_b=stage_b, student_config=cfg,
                         args=vars(a) | {"manifest": str(a.manifest)}), path)

    def metric(val):                              # lower is better
        return val["loss"] if a.select_by == "loss" else val["depth_absrel_vs_teacher"]

    t_start, t_last = time.time(), time.perf_counter()
    stop_at = a.max_steps if a.max_steps is not None else total
    while step < min(total, stop_at):
        epoch = step // spe
        over_budget = False
        for batch in make_loader(ds_train, 1, epoch, a.seed, True, a.workers, start=step - epoch * spe):
            x = batch["images"].to(device, non_blocking=True)                              # [1, 4, 3, H, W]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, a.lr, a.lr_floor)
            if depth_start is not None and step >= depth_start and not stage_b:       # the A -> B switch (once; survives resume via last.pt)
                if (a.out / "best.pt").exists():
                    shutil.copy(a.out / "best.pt", a.out / "best_stageA.pt")           # the feature-only model, kept for comparison
                stage_b, best = True, float("inf")                                      # "best" restarts: stage B is judged on its own
                checkpoint(a.out / "last_stageA.pt")
                write(dict(step=step, stage_b_started=True))
                print(f"stage B starts at step {step}: best.pt -> best_stageA.pt, last_stageA.pt saved, best reset", flush=True)
            with torch.autocast(**amp):
                t_feats = features(net, x)
                s_feats, _ = student(x)
            s_f32 = [(p.float(), c.float()) for p, c in s_feats]
            loss, st = feature_loss(s_f32, t_feats, net.head.norm, a.cos_weight, a.cam_weight)
            loss = a.feat_weight * loss
            if stage_b:                                                                  # + depth through the frozen head vs the teacher's depth
                with torch.no_grad():
                    t_depth = head_depth(net, t_feats, *x.shape[-2:])
                l_depth, st_d = depth_loss(head_depth(net, s_f32, *x.shape[-2:]), t_depth, a.depth_weight, a.grad_weight)
                loss, st = loss + l_depth, {**st, **st_d}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), a.clip)
            opt.step()
            step += 1
            if step % a.log_every == 0 or step == 1:
                now = time.perf_counter()
                rec = dict(step=step, epoch=epoch, stage="B" if stage_b else "A", loss=loss.item(), lr=opt.param_groups[0]["lr"], grad_norm=float(gn),
                           sec_per_step=(now - t_last) / (1 if step == 1 else a.log_every), scene=int(batch["scene"][0]),
                           max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0, **st)
                t_last = now
                write(rec)
                print(f"step {step:6d}/{total} ep {epoch} loss {rec['loss']:.4f} L3/cos {st[f'L{n_layers - 1}/cos']:.3f} lr {rec['lr']:.2e} "
                      f"gn {rec['grad_norm']:.2f} {rec['sec_per_step']:.2f}s/step mem {rec['max_mem_gb']:.1f}GB", flush=True)
            if step % a.ckpt_every == 0:
                checkpoint()
            over_budget = a.time_budget_min is not None and (time.time() - t_start) / 60 > a.time_budget_min
            if step >= stop_at or step % spe == 0 or over_budget:
                break
        if step % spe == 0 or step >= stop_at:                                             # end of an epoch (or of a smoke run): validate
            val, n = validate(a, net, student, ds_val, device, amp)
            write(dict(step=step, epoch=epoch, val=val, val_windows=n))
            print(f"[val] step {step} epoch {epoch}: " + ", ".join(f"{k} {v:.4f}" for k, v in val.items() if "/" not in k), flush=True)
            if metric(val) < best:
                best = metric(val)
                save_atomic(dict(student=student.state_dict(), step=step, val=val, stage_b=stage_b, student_config=cfg), a.out / "best.pt")
            checkpoint()
        if over_budget and step < min(total, stop_at):
            checkpoint()
            print(f"time budget reached at step {step}: checkpoint saved, run the same command again to continue", flush=True)
            return EXIT_TIME_BUDGET
    if step >= total:
        save_atomic(dict(student=student.state_dict(), step=step, student_config=cfg, args=vars(a) | {"manifest": str(a.manifest)}), a.out / "final.pt")
        print(f"done: {step} steps, best val {a.select_by} {best:.4f}; final.pt written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
