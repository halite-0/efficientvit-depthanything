#!/usr/bin/env python3
"""Online knowledge distillation: DA3-GIANT backbone -> TinyViT student.

The frozen DA3 teacher runs on the fly every step (no feature cache), so every step
sees a fresh random multi-view window from ASE. The student replaces DA3's DinoV2
backbone and is trained to reproduce the 4 decoder-facing (tokens, camera-token)
pairs, and - through DA3's own frozen DualDPT head and camera decoder - the teacher's
depth maps, confidence and camera poses.

Loss = l_feat * mean_i token_loss(student_i, teacher_i)       (in head.norm space)
     + l_cam  * relMSE(student cam token, teacher cam token)  (last level -> cam_dec)
     + l_pose * smoothL1(cam_dec(student), cam_dec(teacher))
     + l_depth* SILog(student depth, teacher depth)           (per scene, all views)
     + l_grad * log-depth gradient matching
     + l_conf * L1(log conf)

Auto-resumes from <out>/last.pt, so you can simply re-submit the same sbatch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import kd_utils as K  # sets up sys.path for repo / DA3
from ase_zip_dataset import ASEMultiViewDataset, collate_scenes
from student_models.da3_student import build_student


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-manifest", default="data/distillation/ase_manifests/train.jsonl")
    p.add_argument("--val-manifest", default="data/distillation/ase_manifests/val.jsonl")
    p.add_argument("--out", default="results/distill/tinyvit_da3giant")
    p.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    p.add_argument("--device", default="cuda")
    # data
    p.add_argument("--views", type=int, default=4, help="views per scene sample")
    p.add_argument("--batch", type=int, default=2, help="scenes per step")
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--stride-min", type=int, default=3)
    p.add_argument("--stride-max", type=int, default=15)
    p.add_argument("--workers", type=int, default=6)
    # student
    p.add_argument("--neck-dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--global-pool", type=int, default=2)
    # optimisation
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--encoder-lr-mult", type=float, default=0.2)
    p.add_argument("--freeze-encoder-steps", type=int, default=500)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--head-fp32", action="store_true", help="run frozen DA3 head in fp32 (more memory)")
    # loss weights
    p.add_argument("--l-feat", type=float, default=1.0)
    p.add_argument("--l-cam", type=float, default=0.5)
    p.add_argument("--l-pose", type=float, default=1.0)
    p.add_argument("--l-depth", type=float, default=1.0)
    p.add_argument("--l-grad", type=float, default=0.5)
    p.add_argument("--l-conf", type=float, default=0.05)
    # bookkeeping
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-limit", type=int, default=0, help="max val scenes (0 = all)")
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--init-from", default="",
                   help="start from this checkpoint's student weights (fresh optimiser/schedule); "
                        "ignored when resuming from <out>/last.pt")
    p.add_argument("--smoke", action="store_true", help="30 steps, tiny val, to check the pipeline")
    a = p.parse_args()
    if a.smoke:
        a.steps, a.val_every, a.ckpt_every, a.log_every = 30, 15, 15, 5
        a.val_limit, a.warmup, a.freeze_encoder_steps = 2, 5, 5
        a.workers = min(a.workers, 2)
        a.out = a.out.rstrip("/") + "_smoke"
    return a


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def compute_losses(args, net, student, images, t_feats, t_out):
    H, W = images.shape[-2:]
    dev = images.device.type
    with torch.autocast(device_type=dev, dtype=K.amp_dtype(), enabled=(dev == "cuda")):
        s_feats, _ = student(images)
    if args.head_fp32 or dev != "cuda":
        head_in = tuple((t.float(), c.float()) for t, c in s_feats)
        s_out, s_pose = K.run_student_heads(net, head_in, H, W)
    else:
        with torch.autocast(device_type=dev, dtype=K.amp_dtype()):
            s_out, s_pose = K.run_student_heads(net, s_feats, H, W)

    L = {}
    L["feat"] = sum(K.token_loss(s[0], t[0], net.head.norm) for s, t in zip(s_feats, t_feats)) / len(t_feats)
    # Last level feeds cam_dec, so weight it as much as all the others combined.
    L["cam"] = 0.5 * K.relative_mse(s_feats[-1][1], t_feats[-1][1]) + 0.5 * sum(
        K.relative_mse(s[1], t[1]) for s, t in zip(s_feats, t_feats)) / len(t_feats)
    with torch.no_grad():
        t_pose = net.cam_dec(t_feats[-1][1])
    L["pose"] = F.smooth_l1_loss(s_pose.float(), t_pose.float(), beta=0.1)
    L["depth"] = K.silog_loss(s_out.depth, t_out.depth)
    L["grad"] = K.grad_loss(s_out.depth, t_out.depth)
    L["conf"] = (torch.log(s_out.depth_conf.float().clamp_min(1e-6)) -
                 torch.log(t_out.depth_conf.float().clamp_min(1e-6))).abs().mean()
    w = {"feat": args.l_feat, "cam": args.l_cam, "pose": args.l_pose,
         "depth": args.l_depth, "grad": args.l_grad, "conf": args.l_conf}
    total = sum(w[k] * v for k, v in L.items())
    return total, L, s_out, s_pose


@torch.no_grad()
def validate(args, net, tap, student, loader, device):
    student.eval()
    rows = []
    for i, batch in enumerate(loader):
        if args.val_limit and i >= args.val_limit:
            break
        images = batch["images"].to(device, non_blocking=True)
        t_feats, t_out = K.run_teacher(net, tap, images)
        total, L, s_out, s_pose = compute_losses(args, net, student, images, t_feats, t_out)
        if "extrinsics" in t_out and s_pose is not None:
            from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri
            from depth_anything_3.utils.geometry import affine_inverse
            c2w, _ = pose_encoding_to_extri_intri(s_pose.float(), tuple(images.shape[-2:]))
            s_ext = affine_inverse(c2w)
        for b in range(images.shape[0]):
            m = K.depth_metrics(s_out.depth[b], t_out.depth[b])
            m["loss"] = float(total)
            m.update({f"l_{k}": float(v) for k, v in L.items()})
            if "extrinsics" in t_out and s_pose is not None:
                m["rot_err_deg"] = K.rotation_error_deg(s_ext[b], t_out.extrinsics[b])
            rows.append(m)
    student.train()
    keys = sorted({k for r in rows for k in r})
    return {k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows)) for k in keys}


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable - run inside a GPU allocation.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    # ---------------- teacher ----------------
    print(f"Loading teacher {args.teacher} ...", flush=True)
    api = K.load_teacher(args.teacher, device)
    net = api.model
    tap = K.BackboneTap(net)
    E = K.teacher_dim(net)
    print(f"Teacher embed dim E={E}, head dim_in={net.head.norm.normalized_shape}", flush=True)

    # ---------------- student ----------------
    student = build_student(teacher_dim=E, pretrained_encoder=True, neck_dim=args.neck_dim,
                            heads=args.heads, global_pool=args.global_pool).to(device).train()
    n_s = K.count_params(student)
    n_t = K.count_params(net.backbone)
    n_h = K.count_params(net.head) + (K.count_params(net.cam_dec) if net.cam_dec is not None else 0)
    print(f"Params: teacher backbone {n_t/1e6:.1f}M | student backbone {n_s/1e6:.1f}M "
          f"| shared DA3 head+cam_dec {n_h/1e6:.1f}M", flush=True)

    enc_params = list(student.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    new_params = [p for p in student.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([
        {"params": new_params, "lr": args.lr},
        {"params": enc_params, "lr": args.lr * args.encoder_lr_mult},
    ], weight_decay=args.wd, betas=(0.9, 0.99))

    def lr_new(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    def lr_enc(step):
        return 0.0 if step < args.freeze_encoder_steps else lr_new(step)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_new, lr_enc])

    step, best = 0, float("inf")
    last = out / "last.pt"
    if last.exists() and not args.no_resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        step, best = ck["step"], ck.get("best", float("inf"))
        print(f"Resumed from {last} at step {step} (best val abs_rel {best:.4f})", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        print(f"Initialised student from {args.init_from} (step {ck.get('step')})", flush=True)

    # ---------------- data ----------------
    train_ds = ASEMultiViewDataset(args.train_manifest, num_views=args.views,
                                   process_res=args.process_res, mode="train",
                                   stride_range=(args.stride_min, args.stride_max), repeats=1000)
    val_ds = ASEMultiViewDataset(args.val_manifest, num_views=args.views,
                                 process_res=args.process_res, mode="eval",
                                 stride_range=(args.stride_min, args.stride_max))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, collate_fn=collate_scenes,
                              pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.workers),
                            collate_fn=collate_scenes)
    print(f"Train scenes {len(train_ds.rows)} | val scenes {len(val_ds.rows)} | "
          f"views {args.views} | batch {args.batch} | res {args.process_res}", flush=True)

    def save(path, extra=None):
        state = {
            "student": student.state_dict(),
            "student_config": student.config,
            "encoder_factory": "student_models.tinyvit_encoder:build_tinyvit_encoder",
            "teacher": args.teacher,
            "teacher_model_name": getattr(api, "model_name", "da3-giant"),
            "process_res": args.process_res,
            "step": step, "best": best, "args": vars(args),
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        }
        if extra:
            state.update(extra)
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    log_f = open(out / "log.jsonl", "a")
    it = infinite(train_loader)
    t0, acc = time.time(), {}
    while step < args.steps:
        batch = next(it)
        images = batch["images"].to(device, non_blocking=True)
        t_feats, t_out = K.run_teacher(net, tap, images)
        total, L, _, _ = compute_losses(args, net, student, images, t_feats, t_out)

        opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        step += 1

        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["total"] = acc.get("total", 0.0) + float(total)
        acc["n"] = acc.get("n", 0) + 1

        if step % args.log_every == 0 or step == 1:
            n = acc.pop("n")
            rec = {"step": step, **{k: v / n for k, v in acc.items()},
                   "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
                   "sec_per_step": (time.time() - t0) / n}
            if device.type == "cuda":
                rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            acc, t0 = {}, time.time()

        if step % args.val_every == 0 or step == args.steps:
            v = validate(args, net, tap, student, val_loader, device)
            v["step"] = step
            print("VAL " + " ".join(f"{k}={x:.4g}" for k, x in v.items()), flush=True)
            log_f.write(json.dumps({"val": v}) + "\n"); log_f.flush()
            if v.get("abs_rel", float("inf")) < best:
                best = v["abs_rel"]
                save(out / "best.pt", {"val": v})
                print(f"  new best val abs_rel={best:.4f} -> {out/'best.pt'}", flush=True)

        if step % args.ckpt_every == 0 or step == args.steps:
            save(last)

    tap.remove()
    print(f"Done. best val abs_rel (student vs teacher depth) = {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
