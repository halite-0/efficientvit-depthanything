"""Dynamic input sizing for DA3 distillation.

DA3 needs H and W to be multiples of its patch size (14). `fit_size` picks the
LARGEST such size that does not exceed the source frame, so we never upsample
(704x704 -> 700x700, 1920x1080 -> 1918x1078, ...).

A *bucket* is a requested training shape. `resolve_bucket` clamps it to what the
source frame can supply, so one bucket list works for any dataset/resolution.
"""
from __future__ import annotations

PATCH = 14


def fit_size(h: int, w: int, patch: int = PATCH, max_tokens: int | None = None) -> tuple[int, int]:
    """Largest (H, W), each a multiple of `patch` and <= (h, w).

    If `max_tokens` is given and (H/patch)*(W/patch) exceeds it, shrink (aspect preserved,
    still multiples of `patch`) until it fits. Shrinking is a downscale, never an upscale.
    """
    H, W = (h // patch) * patch, (w // patch) * patch
    if H == 0 or W == 0:
        raise ValueError(f"frame {h}x{w} is smaller than one {patch}px patch")
    if max_tokens is not None:
        gh, gw = H // patch, W // patch
        while gh * gw > max_tokens and (gh > 1 or gw > 1):
            # drop one patch row/col from the longer side to keep aspect roughly constant
            if gh >= gw and gh > 1:
                gh -= 1
            elif gw > 1:
                gw -= 1
            else:
                gh -= 1
        H, W = gh * patch, gw * patch
    return H, W


def resolve_bucket(bucket: tuple[int, int], native: tuple[int, int], patch: int = PATCH) -> tuple[int, int]:
    """Clamp a requested bucket to the largest no-upsample size the frame supports."""
    fh, fw = fit_size(*native, patch=patch)
    bh = max(patch, (bucket[0] // patch) * patch)
    bw = max(patch, (bucket[1] // patch) * patch)
    return min(bh, fh), min(bw, fw)


def tokens(hw: tuple[int, int], patch: int = PATCH) -> int:
    return (hw[0] // patch) * (hw[1] // patch)


def parse_bucket(spec: str) -> tuple[tuple[int, int], str]:
    """'700x700' -> ((700,700),'resize'); 'c700x504' -> ((700,504),'crop'); 'max' -> ((0,0),'max')."""
    spec = spec.strip().lower()
    if spec == "max":
        return (0, 0), "max"
    mode = "resize"
    if spec.startswith("c"):
        mode, spec = "crop", spec[1:]
    h, w = spec.split("x")
    return (int(h), int(w)), mode
