"""Evaluate a stage-1 student on the held-out TEST scenes, and time it on CPU.

Accuracy (GPU), writes <ckpt dir>/eval_test.json:
  python -m distill.eval_stage1 --ckpt runs/stage1_s320/last.pt --split-file distill/splits/ase_400_320-40-40_seed0.json
Latency (CPU, no data needed), writes <ckpt dir>/latency.json:
  python -m distill.eval_stage1 --ckpt runs/stage1_s320/last.pt --latency --threads 8

Accuracy metrics (AbsRel = mean |p-g|/g, delta1 = frac max(p/g,g/p) < 1.25, mean over images):
  vs_teacher          student depth vs DA3-LARGE depth, no alignment (same as the in-training check)
  vs_teacher_aligned  same after per-image median scaling
  gt_student/gt_teacher  each model vs ASE ground-truth depth after per-image median scaling (DA3 depth is only
                      defined up to scale, and ASE depth units / ray-vs-z convention are unverified, so the teacher's
                      own score is the ceiling: judge the student by the gap to the teacher, not the absolute value)
Invalid GT pixels (0 and 65535) are masked. Do not tune anything on the test split.
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Depth-Anything-3" / "src"))  # vendored DA3, as in train_stage1

from .data import IMAGENET_MEAN, IMAGENET_STD, list_frames
from .models import RepViTStudent, _Fp32Out, backbone_spec, load_da3
from .sizing import fit_size, parse_bucket, resolve_bucket

DEPTH_ARGS = (None, None, [], False, False, "saddle_balanced")  # same call as models.depth_agreement


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, help="JSON from make_split.py")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data-root", type=Path, default=None, help="default: root_hint in the split file")
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--first-per-scene", type=int, default=None,
                    help="take the first N frames of EACH scene (after --frame-stride): equal weight per scene. "
                         "--frame-stride 1 = the first N consecutive frames; 10 = frames 0,10,...,10(N-1)")
    ap.add_argument("--max-images", type=int, default=None, help="spread evenly over the split (smoke tests)")
    ap.add_argument("--size", default="max", help="'max' (center crop, 700x700 for 704 frames), 'HxW' resize, 'cHxW' crop")
    ap.add_argument("--views", type=int, default=1, help=">1: consecutive frames of a scene evaluated jointly (xview ckpts)")
    ap.add_argument("--batch-size", type=int, default=None, help="default 8 (single view) / 2 (multi-view)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--latency", action="store_true", help="time student vs teacher on CPU instead of accuracy")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lat-sizes", nargs="+", default=["504x504", "700x700"])
    ap.add_argument("--lat-repeats", type=int, default=5)
    ap.add_argument("--lat-batch-sizes", type=int, nargs="+", default=[1], help="e.g. 1 2 4 8 16 (also written to latency_scaling.csv)")
    ap.add_argument("--lat-scene", default=None,
                    help="time on REAL frames: the first N frames of this scene (N = batch size / view count), e.g. 400. "
                         "Needs --split-file (for the data root). Default: random input, which gives the same timings")
    ap.add_argument("--depth-only-head", action="store_true",
                    help="latency: patch the depth head to skip the ray branch (same as the tinyvit/fastvit benchmarks)")
    ap.add_argument("--channels-last", action="store_true",
                    help="latency: student weights in channels_last memory format (the default NCHW path is erratic and 5-15x slower at batch 2-6)")
    ap.add_argument("--no-teacher-timing", action="store_true", help="latency: time only the student (teacher columns left empty)")
    ap.add_argument("--lat-mode", default="batch", choices=["batch", "views", "both"],
                    help="batch = N independent images; views = ONE scene with N views (teacher cross-view attention is active)")
    return ap.parse_args(argv)


# ------------------------------------------------------------------ model loading --
def load_models(a, device):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    net = load_da3(ta["teacher"], device, a.random_teacher, ta["teacher_name"])
    spec = backbone_spec(net)
    student = RepViTStudent(spec["out_dim"], spec["n_layers"], ta["student"], pretrained=False, dim=ta["dim"],
                            xview=ta.get("xview", False)).to(device)
    student.load_state_dict(ck["student"])
    student.eval()
    print(f"[ckpt] {a.ckpt}: step {ck['step']}, student {ta['student']}, xview={ta.get('xview', False)}")
    return net, student, ck


# ------------------------------------------------------------------ data --
def depth_path(rgb: str) -> str:
    p = Path(rgb)
    return str(p.parent.parent / "depth" / p.name.replace("vignette", "depth").replace(".jpg", ".png"))


class EvalSet(Dataset):
    """item -> (x [S,3,H,W], gt [S,H,W] float (0 = invalid), scene). Geometry is applied identically to rgb and depth."""

    def __init__(self, groups: list[list[str]], size: str):
        self.groups, self.spec = groups, parse_bucket(size)

    def __len__(self):
        return len(self.groups)

    def _load(self, f: str):
        img = Image.open(f).convert("RGB")
        w0, h0 = img.size
        gt = np.array(Image.open(depth_path(f)), dtype=np.float32)
        gt[gt >= 65535] = 0                                      # invalid sentinel (0 is already invalid)
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        g = torch.from_numpy(gt)[None]
        (bh, bw), mode = self.spec
        if mode == "max":
            (th, tw), mode = fit_size(h0, w0), "crop"
        else:
            th, tw = resolve_bucket((bh, bw), (h0, w0))
        if mode == "crop":
            top, left = (h0 - th) // 2, (w0 - tw) // 2
            x, g = x[:, top:top + th, left:left + tw], g[:, top:top + th, left:left + tw]
        elif (th, tw) != (h0, w0):
            x = F.interpolate(x[None], size=(th, tw), mode="bilinear", antialias=True, align_corners=False)[0]
            g = F.interpolate(g[None], size=(th, tw), mode="nearest")[0]
        return (x - IMAGENET_MEAN) / IMAGENET_STD, g[0]

    def __getitem__(self, i):
        loaded = [self._load(f) for f in self.groups[i]]
        return torch.stack([l[0] for l in loaded]), torch.stack([l[1] for l in loaded]), Path(self.groups[i][0]).parent.parent.name


def make_groups(files: list[str], views: int) -> list[list[str]]:
    """Consecutive (stride-spaced) frames of one scene, `views` per group; incomplete tails are dropped."""
    if views == 1:
        return [[f] for f in files]
    by_scene: dict[str, list[str]] = {}
    for f in files:
        by_scene.setdefault(Path(f).parent.parent.name, []).append(f)
    return [fs[i:i + views] for fs in by_scene.values() for i in range(0, len(fs) - views + 1, views)]


# ------------------------------------------------------------------ metrics --
GT_TO_M = 1000.0   # ASE depth PNGs look like millimetres (scene 405: 847-10,591); UNVERIFIED, so RMSE vs GT is "m, assumed mm"


def rel_metrics(p, g, mask):
    """AbsRel, delta1 (<1.25) and RMSE, the metrics Depth Anything reports (plus RMSE). RMSE is in the units of g."""
    p, g = p[mask].clamp(min=1e-6), g[mask]
    return dict(absrel=((p - g).abs() / g).mean().item(),
                delta1=(torch.maximum(p / g, g / p) < 1.25).float().mean().item(),
                rmse=((p - g) ** 2).mean().sqrt().item())


def aligned_metrics(p, g, mask):
    """Median-scale p to g, then rel_metrics. Returns None if there is nothing valid."""
    mask = mask & (p > 0) & (g > 0)
    if mask.sum() < 100:
        return None
    p = p * (g[mask].median() / p[mask].median().clamp(min=1e-6))
    return rel_metrics(p, g, mask)


@torch.no_grad()
def predict(net, backbone, x5, amp):
    orig = net.backbone
    net.backbone = backbone
    try:
        with torch.autocast(**amp):
            d = net(x5, *DEPTH_ARGS)["depth"].float()
    finally:
        net.backbone = orig
    return d.reshape(x5.shape[0], x5.shape[1], *x5.shape[-2:])


def run_accuracy(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    assert a.split_file, "--split-file is required for the accuracy eval"
    split = json.load(open(a.split_file))
    root = a.data_root or Path(split["root_hint"])
    if a.first_per_scene:
        assert not a.max_images, "use either --first-per-scene or --max-images"
        files = []
        for sc in split[a.split]:
            files += list_frames(root, a.frame_stride, None, scenes=[sc])[: a.first_per_scene]
    else:
        files = list_frames(root, a.frame_stride, a.max_images, scenes=split[a.split])
    groups = make_groups(files, a.views)
    print(f"[data] split '{a.split}': {len(split[a.split])} scenes, {len(files)} frames -> {len(groups)} samples of {a.views} view(s)")
    net, student, ck = load_models(a, device)
    sbb = _Fp32Out(student)
    bs = a.batch_size or (8 if a.views == 1 else 2)
    ds = EvalSet(groups, a.size)
    dl = DataLoader(ds, batch_size=bs, num_workers=a.workers, shuffle=False)

    rows = []  # one dict per image
    t0 = time.time()
    for bi, (x, gt, scenes) in enumerate(dl):
        x, gt = x.to(device), gt.to(device) / GT_TO_M            # GT in meters (assumed mm) so RMSE vs GT is in m
        d_t = predict(net, net.backbone, x, amp)
        d_s = predict(net, sbb, x, amp)
        for b in range(x.shape[0]):
            for v in range(x.shape[1]):
                t, s, g = d_t[b, v], d_s[b, v], gt[b, v]
                r = dict(scene=scenes[b], frame=Path(ds.groups[bi * bs + b][v]).stem)
                r["vs_teacher"] = rel_metrics(s, t, t > 0)
                r["vs_teacher_aligned"] = aligned_metrics(s, t, t > 0)
                valid = g > 0
                r["gt_student"] = aligned_metrics(s, g, valid)
                r["gt_teacher"] = aligned_metrics(t, g, valid)
                rows.append(r)
        if bi % 20 == 0:
            print(f"  batch {bi + 1}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)

    keys = ["vs_teacher", "vs_teacher_aligned", "gt_student", "gt_teacher"]
    METRICS = ("absrel", "delta1", "rmse")

    def agg(rs):
        out = {}
        for k in keys:
            vals = [r[k] for r in rs if r[k] is not None]
            out[k] = {m: S.mean(v[m] for v in vals) for m in METRICS} if vals else None
        return out

    scenes = sorted({r["scene"] for r in rows}, key=int)
    res = dict(ckpt=str(a.ckpt), ckpt_step=ck["step"], split=a.split, split_file=str(a.split_file), n_scenes=len(scenes),
               n_images=len(rows), views=a.views, size=a.size, frame_stride=a.frame_stride,
               first_per_scene=a.first_per_scene, summary=agg(rows),
               per_scene={s: agg([r for r in rows if r["scene"] == s]) for s in scenes})
    tag = f"_first{a.first_per_scene}s{a.frame_stride}" if a.first_per_scene else ""   # different protocol, different file
    out = a.out or a.ckpt.parent / f"eval_{a.split}{'_mv%d' % a.views if a.views > 1 else ''}{tag}.json"
    out.write_text(json.dumps(res, indent=1))
    write_csvs(out, rows, scenes, keys, METRICS, a, ck)

    print(f"\n== {a.split} ({len(scenes)} scenes, {len(rows)} images, size {a.size}, {a.views} view(s)), ckpt step {ck['step']}")
    print(f"{'':22s}{'AbsRel':>9s}{'delta1':>9s}{'RMSE':>9s}   (RMSE: m for GT rows, DA3 units for teacher rows)")
    for k, name in zip(keys, ["student vs teacher", "  (median-aligned)", "student vs GT", "teacher vs GT"]):
        m = res["summary"][k]
        print(f"{name:22s}{m['absrel']:9.4f}{m['delta1']:9.4f}{m['rmse']:9.4f}" if m else f"{name:22s}   n/a")
    print(f"[written] {out}")


# ------------------------------------------------------------------ csv --
# long format, one row per (scene, pred, ref, align): stack the files of different students to compare them
CSV_ROWS = [("vs_teacher", "student", "teacher", "none"), ("vs_teacher_aligned", "student", "teacher", "median"),
            ("gt_student", "student", "gt", "median"), ("gt_teacher", "teacher", "gt", "median")]


def write_csvs(out: Path, rows, scenes, keys, metrics, a, ck):
    import csv
    ta = ck["args"]
    meta = dict(model=ta["student"], run=a.ckpt.parent.name, ckpt_step=ck["step"], eval_set=Path(a.split_file).stem,
                frames=f"first{a.first_per_scene}_stride{a.frame_stride}" if a.first_per_scene else f"stride{a.frame_stride}",
                views=a.views, size=a.size)
    head = list(meta) + ["scene", "frame", "pred", "ref", "align", "n_frames", *metrics, "rmse_unit"]

    def unit(ref):
        return "m (GT assumed mm)" if ref == "gt" else "da3_units"

    def mean_row(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return (len(vals), *[S.mean(v[m] for v in vals) for m in metrics]) if vals else (0, *[float("nan")] * len(metrics))

    per_frame = out.with_name(out.stem + "_per_frame.csv")
    with open(per_frame, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head)
        for r in rows:
            for key, pred, ref, align in CSV_ROWS:
                if r[key] is not None:
                    w.writerow([*meta.values(), r["scene"], r["frame"], pred, ref, align, 1, *[r[key][m] for m in metrics], unit(ref)])
    per_scene = out.with_name(out.stem + "_per_scene.csv")
    with open(per_scene, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head)
        for key, pred, ref, align in CSV_ROWS:
            sm = []
            for sc in scenes:
                n, *vals = mean_row([r for r in rows if r["scene"] == sc], key)
                w.writerow([*meta.values(), sc, "mean", pred, ref, align, n, *vals, unit(ref)]); sm.append(vals)
            n, *vals = mean_row(rows, key)
            w.writerow([*meta.values(), "ALL_FRAMES", "mean", pred, ref, align, n, *vals, unit(ref)])          # every frame equal
            w.writerow([*meta.values(), "SCENE_MEAN", "mean", pred, ref, align, len(scenes), *[S.mean(c) for c in zip(*sm)], unit(ref)])  # every scene equal
    print(f"[written] {per_scene}\n[written] {per_frame}")


# ------------------------------------------------------------------ latency --
def sync_time(fn, repeats, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return 1000 * S.median(ts)


def cpu_model() -> str:
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        return "unknown"


@torch.no_grad()
def run_latency(a):
    import csv
    import platform
    torch.set_num_threads(a.threads)
    net, student, ck = load_models(a, torch.device("cpu"))
    student.reparameterize()                      # fuse RepViT branches (inference form)
    if a.channels_last:
        student.to(memory_format=torch.channels_last)
    sbb = _Fp32Out(student)
    amp = dict(device_type="cpu", enabled=False)
    if a.depth_only_head:
        from .head_utils import make_head_depth_only
        make_head_depth_only(net.head)
    res = dict(depth_only_head=a.depth_only_head, channels_last=a.channels_last, ckpt=str(a.ckpt), threads=a.threads, torch=torch.__version__, repeats=a.lat_repeats, cpu=cpu_model(),
               node=platform.node(), sizes={}, scaling={})
    batches = sorted(set(a.lat_batch_sizes) | {1})
    modes = ["batch", "views"] if a.lat_mode == "both" else [a.lat_mode]
    csv_rows = []
    real = None   # size -> (N,3,H,W) normalized frames, loaded once and NOT counted in the timings
    if a.lat_scene:
        assert a.split_file, "--lat-scene needs --split-file (its root_hint is the data root)"
        root = a.data_root or Path(json.load(open(a.split_file))["root_hint"])
        files = list_frames(root, 1, None, scenes=[a.lat_scene])[: max(batches)]
        assert len(files) >= max(batches), f"scene {a.lat_scene} has only {len(files)} frames"
        real = {}
        for sz in a.lat_sizes:
            ds_ = EvalSet([[f] for f in files], sz)
            real[sz] = torch.stack([ds_[i][0][0] for i in range(len(files))])
        res["input"] = f"scene {a.lat_scene}, first N frames ({Path(files[0]).name} ...)"
    else:
        res["input"] = "random"
    input_kind = f"scene{a.lat_scene}" if a.lat_scene else "random"

    def measure(x, B):
        reps = a.lat_repeats if B <= 4 else min(a.lat_repeats, 3)      # big batches are slow: fewer repeats
        warm = 2 if B <= 2 else 1
        nan = float("nan")
        r = dict(
            teacher_backbone_ms=nan if a.no_teacher_timing else sync_time(lambda: net.backbone(x, cam_token=None, export_feat_layers=[]), reps, warm),
            student_backbone_ms=sync_time(lambda: student(x), reps, warm),
            teacher_full_ms=nan if a.no_teacher_timing else sync_time(lambda: predict(net, net.backbone, x, amp), reps, warm),
            student_full_ms=sync_time(lambda: predict(net, sbb, x, amp), reps, warm))
        r["backbone_speedup"] = r["teacher_backbone_ms"] / r["student_backbone_ms"]
        r["full_speedup"] = r["teacher_full_ms"] / r["student_full_ms"]
        r["repeats"] = reps
        return r

    out = a.out or a.ckpt.parent / "latency.json"
    csv_path = out.with_name(out.stem + "_scaling.csv")

    def dump():   # called after every measurement, so a timeout still leaves the finished rows on disk
        out.write_text(json.dumps(res, indent=1))
        with open(csv_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["model", "run", "cpu", "threads", "size", "mode", "batch", "repeats",
                         "teacher_backbone_ms", "student_backbone_ms", "teacher_full_ms", "student_full_ms",
                         "teacher_backbone_ms_per_img", "student_backbone_ms_per_img", "teacher_full_ms_per_img", "student_full_ms_per_img",
                         "backbone_speedup", "full_speedup", "input"])
            wr.writerows(csv_rows)

    for sz in a.lat_sizes:
        h, w = map(int, sz.split("x"))
        res["scaling"][sz] = {}
        for mode in modes:
            res["scaling"][sz][mode] = {}
            for B in batches:
                if mode == "views" and B == 1 and "batch" in modes:
                    continue                                              # identical to batch=1
                if real is not None:
                    x = real[sz][:B][:, None] if mode == "batch" else real[sz][:B][None]
                else:
                    x = torch.randn(B, 1, 3, h, w) if mode == "batch" else torch.randn(1, B, 3, h, w)
                r = measure(x, B)
                res["scaling"][sz][mode][B] = r
                if B == 1 and mode == modes[0]:
                    res["sizes"][sz] = {k: v for k, v in r.items() if k != "repeats"}   # same keys as the original latency.json
                csv_rows.append([ck["args"]["student"], a.ckpt.parent.name, res["cpu"], a.threads, sz, mode, B, r["repeats"],
                                 *[round(r[k], 1) for k in ("teacher_backbone_ms", "student_backbone_ms", "teacher_full_ms", "student_full_ms")],
                                 *[round(r[k] / B, 1) for k in ("teacher_backbone_ms", "student_backbone_ms", "teacher_full_ms", "student_full_ms")],
                                 round(r["backbone_speedup"], 2), round(r["full_speedup"], 2), input_kind])
                print(f"{sz} {mode} B={B:<2d}: backbone teacher {r['teacher_backbone_ms']:.0f} vs student {r['student_backbone_ms']:.0f} ms "
                      f"({r['backbone_speedup']:.1f}x); full {r['teacher_full_ms']:.0f} vs {r['student_full_ms']:.0f} ms "
                      f"({r['full_speedup']:.1f}x); per image full: student {r['student_full_ms'] / B:.0f} ms", flush=True)
                dump()
    dump()
    print(f"[written] {out}\n[written] {csv_path}")


if __name__ == "__main__":
    args = get_args()
    run_latency(args) if args.latency else run_accuracy(args)
