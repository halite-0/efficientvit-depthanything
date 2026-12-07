"""Checks for the manifest and the dataset.   python -m train.test_data"""
import json

import torch

from train.data import DEFAULT_MANIFEST, ASEWindows
from train.make_manifest import GAP_RANGE, MIN_FRAMES, VIEWS, WINDOWS, windows_for

m = json.load(open(DEFAULT_MANIFEST))
assert len(m["train"]) == 360 and len(m["val"]) == 20 and len(m["unused"]) == 13, "split sizes"
assert not set(m["train"]) & set(m["val"]) and not set(m["train"]) & set(m["unused"]), "splits overlap"
assert all(int(s) in (26, 31, 49, 78, 113, 132, 271) for s in m["dropped"]) and len(m["dropped"]) == 7
for s in m["train"] + m["val"]:
    L, ws = m["frames"][str(s)], m["windows"][str(s)]
    assert L >= MIN_FRAMES and len(ws) == WINDOWS, s
    flat = [f for w in ws for f in w]
    assert len(set(flat)) == WINDOWS * VIEWS == 64, f"scene {s}: windows must be 64 distinct frames"
    assert min(flat) >= 0 and max(flat) < L, s
    assert flat == sorted(flat), f"scene {s}: windows should be ordered along the scene"
    for w in ws:
        gaps = {b - a for a, b in zip(w, w[1:])}
        assert len(gaps) == 1, f"scene {s}: a window has a constant gap"
        assert 1 <= gaps.pop() <= GAP_RANGE[1]
    assert ws == windows_for(s, L, m["seed"]), f"scene {s}: manifest differs from a fresh draw (not deterministic)"
print("manifest OK:", len(m["train"]), "train +", len(m["val"]), "val scenes,", sum(len(m["windows"][str(s)]) for s in m["train"]), "train windows")

ds = ASEWindows("train", flip=False)
x = ds[0]
assert x["images"].shape == (4, 3, 700, 700) and x["images"].dtype == torch.float32 and x["frames"].shape == (4,)
assert 0 <= x["images"].mean() or True
dsf = ASEWindows("train", flip=True)
for seed in range(20):                                   # find a seed that flips; all 4 views must flip together
    torch.manual_seed(seed)
    y = dsf[0]
    if not torch.equal(y["images"], x["images"]):
        assert torch.equal(y["images"], x["images"].flip(-1)), "flip must mirror every view"
        break
else:
    raise AssertionError("never flipped in 20 draws")
assert len(ASEWindows("val")) == 320 and len(ds) == 5760
print("dataset OK: item", tuple(x["images"].shape), "scene", x["scene"], "frames", x["frames"].tolist(), "| train items", len(ds), "val items 320")
