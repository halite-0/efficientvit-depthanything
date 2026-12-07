"""Connects the training loop's registry call, build(out_dim, n_layers, **kwargs), to the shared adapter in student_models/ (PR #1):
    student_models.da3_student.build_student(trunk=..., teacher_dim=...)   with teacher_dim = out_dim // 2 (the adapter doubles it: local + global)

The four registered names only differ in the default trunk (override with --student-kwargs '{"trunk": "..."}'):
    repvit -> repvit_m2_3   tinyvit -> tinyvit_21m (needs the TinyViT git submodule)   fastvit -> fastvit_sa24   efficientvit -> efficientvit_b2
Other kwargs go straight to build_student: pretrained_encoder (False = random trunk, for tests), trunk_res, cross_view, cam_out, neck_dim, heads, ...
The adapter returns zero camera tokens unless cam_out=True, so train with --cam-weight 0 for these students.

Pretrained trunk weights normally come from the Hugging Face cache (timm downloads them). To use a file you stored yourself instead, pass
    --student-kwargs '{"trunk_weights": "/path/to/the/timm/checkpoint.pth"}'     (a timm checkpoint for that trunk: .pth / .bin / .safetensors)
No cache and no network are then needed for the trunk. (TinyViT's official weights are fetched by its own code into $TORCH_HOME; put the file there instead.)
"""
from __future__ import annotations

from contextlib import contextmanager

from student_models.da3_student import build_student

DEFAULT_TRUNK = {"repvit": "repvit_m2_3", "tinyvit": "tinyvit_21m", "fastvit": "fastvit_sa24", "efficientvit": "efficientvit_b2"}


@contextmanager
def _timm_local_weights(path: str):
    """While building a timm trunk, make timm read its pretrained weights from `path` instead of the hub (timm's pretrained_cfg_overlay)."""
    import timm
    orig = timm.create_model
    timm.create_model = lambda name, **kw: orig(name, **{**kw, "pretrained_cfg_overlay": dict(file=path)})
    try:
        yield
    finally:
        timm.create_model = orig


def _make(name: str):
    def build(out_dim: int, n_layers: int = 4, trunk: str | None = None, trunk_weights: str | None = None, **kwargs):
        assert out_dim % 2 == 0, "token width must be even (local + global halves)"
        kwargs.setdefault("num_levels", n_layers)
        trunk = trunk or DEFAULT_TRUNK[name]
        if trunk_weights:
            kwargs["pretrained_encoder"] = True            # load the given file (not random weights)
            with _timm_local_weights(trunk_weights):
                return build_student(trunk=trunk, teacher_dim=out_dim // 2, **kwargs)
        return build_student(trunk=trunk, teacher_dim=out_dim // 2, **kwargs)
    build.__name__ = f"build_{name}"
    return build


build_repvit, build_tinyvit, build_fastvit, build_efficientvit = (_make(n) for n in DEFAULT_TRUNK)
