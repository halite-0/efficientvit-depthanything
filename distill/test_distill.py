"""Sanity tests (no real data / weights needed): run from repo root with
    KMP_DUPLICATE_LIB_OK=TRUE python -m distill.test_distill      (the env var is only needed on macOS)
Uses a random-weight DA3-small teacher + synthetic 704x704 'ASE' frames.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Depth-Anything-3" / "src"))

from distill.data import BucketBatchSampler, FrameDataset, list_frames  # noqa: E402
from distill.models import (BackboneIdentityWrapper, RepViTStudent, backbone_spec, depth_agreement,  # noqa: E402
                            load_da3, teacher_features)
from distill.sizing import fit_size, resolve_bucket  # noqa: E402
from distill import train_stage1  # noqa: E402


def test_sizing():
    assert fit_size(704, 704) == (700, 700)
    assert fit_size(1080, 1920) == (1078, 1918)
    assert fit_size(504, 504) == (504, 504)
    assert resolve_bucket((700, 700), (704, 704)) == (700, 700)
    assert resolve_bucket((896, 504), (704, 704)) == (700, 504)      # clamped, never upsampled
    assert resolve_bucket((700, 700), (480, 640)) == (476, 638 // 14 * 14)  # small frame -> smaller bucket
    H, W = fit_size(704, 704, max_tokens=2304)
    assert (H // 14) * (W // 14) <= 2304 and H <= 704 and W <= 704
    print("ok sizing")


def _fake_ase(root: Path):
    rng = np.random.default_rng(0)
    for s in ("0", "1", "2"):
        d = root / s / "rgb"; d.mkdir(parents=True)
        for i in range(6):
            Image.fromarray(rng.integers(0, 255, (704, 704, 3), dtype=np.uint8)).save(d / f"vignette{i:07d}.jpg")
    (root / "download_urls.json").write_text("{}")  # non-scene file must be ignored


def test_data():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); _fake_ase(t)
        files = list_frames(t, stride=2)
        assert len(files) == 9, len(files)           # 3 scenes x ceil(6/2)
        ds = FrameDataset(files, ["max", "504x504", "c700x504", "896x896"])
        assert ds[(0, 0)].shape == (3, 700, 700)
        assert ds[(0, 1)].shape == (3, 504, 504)
        assert ds[(0, 2)].shape == (3, 700, 504)
        assert ds[(0, 3)].shape == (3, 700, 700)     # 896 request clamped: no upsampling
        s = BucketBatchSampler(len(files), ["max", "504x504"], (704, 704), tokens_per_batch=5000)
        assert s.shapes == [(700, 700), (504, 504)] and s.bucket_bs == [2, 3], (s.shapes, s.bucket_bs)
        b = next(iter(s)); assert all(isinstance(i, tuple) for i in b)
        r = BucketBatchSampler(len(files), ["max", "504x504"], (704, 704), 5000, seed=0, start_step=3)
        a_ = [x for _, x in zip(range(5), BucketBatchSampler(len(files), ["max", "504x504"], (704, 704), 5000, seed=0))]
        b_ = [x for _, x in zip(range(2), r)]
        assert a_[3:5] == b_, "resume must reproduce the same batch stream"
    print("ok data")


def _setup(h=224, w=224):
    net = load_da3(device="cpu", random_weights=True, model_name="da3-small")
    spec = backbone_spec(net)
    st = RepViTStudent(spec["out_dim"], spec["n_layers"], "repvit_m0_9", pretrained=False, dim=64)
    return net, spec, st


def test_interface_and_shapes():
    net, spec, st = _setup()
    x = torch.randn(2, 3, 224, 266)
    # (a) teacher wrapped in the student interface leaves the net's output unchanged
    ref = net(x[:, None], None, None, [], False, False, "saddle_balanced")["depth"]
    orig = net.backbone
    net.backbone = BackboneIdentityWrapper(orig)
    out = net(x[:, None], None, None, [], False, False, "saddle_balanced")["depth"]
    net.backbone = orig
    assert torch.allclose(ref, out, atol=1e-5), (ref - out).abs().max()
    # (b) student output matches teacher feats exactly in structure
    tf = teacher_features(net, x)
    sf = st.encode(x)
    assert len(tf) == len(sf) == 4
    for (tp, tc), (sp, sc) in zip(tf, sf):
        assert tp.shape == sp.shape and tc.shape == sc.shape, (tp.shape, sp.shape, tc.shape, sc.shape)
    # (c) student plugged into the frozen net runs end to end (head + cam_dec unchanged)
    d = depth_agreement(net, st.eval(), x)
    assert np.isfinite(d["absrel"]) and 0 <= d["delta1"] <= 1, d
    # (d) multi-view call signature
    feats, aux = st(torch.randn(1, 3, 3, 224, 224))
    assert feats[0][0].shape[:2] == (1, 3) and aux == []
    print("ok interface/shapes", d)


def test_overfit():
    net, spec, st = _setup()
    torch.manual_seed(0)
    x = torch.randn(4, 3, 112, 112)
    tf = teacher_features(net, x)
    opt = torch.optim.AdamW(st.parameters(), lr=2e-3)
    losses = []
    for _ in range(120):
        loss, _ = train_stage1.feature_loss(st.encode(x), tf, "rel", 1.0)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < 0.25 * losses[0], (losses[0], losses[-1])
    print(f"ok overfit: loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def test_train_script_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); _fake_ase(t / "aria")
        out = t / "run"
        argv = ["--data-root", str(t / "aria"), "--out", str(out), "--teacher-name", "da3-small", "--random-teacher",
                "--student", "repvit_m0_9", "--no-pretrained", "--dim", "64", "--buckets", "224x224", "c224x168",
                "--tokens-per-batch", "1200", "--steps", "4", "--ckpt-every", "2", "--log-every", "1",
                "--depth-every", "2", "--workers", "0", "--device", "cpu", "--warmup", "1", "--frame-stride", "3"]
        train_stage1.main(argv)
        assert (out / "last.pt").exists() and (out / "log.jsonl").exists()
        step = torch.load(out / "last.pt", map_location="cpu")["step"]
        assert step == 4, step
        train_stage1.main(argv[:argv.index("--steps")] + ["--steps", "6"] + argv[argv.index("--steps") + 2:])  # resume
        assert torch.load(out / "last.pt", map_location="cpu")["step"] == 6
    print("ok train script (incl. resume)")


if __name__ == "__main__":
    for fn in (test_sizing, test_data, test_interface_and_shapes, test_overfit, test_train_script_end_to_end):
        fn()
    print("ALL OK")
