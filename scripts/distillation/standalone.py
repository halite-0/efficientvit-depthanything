"""Build the distilled TinyViT-DA3 model WITHOUT downloading/loading the 1.1B giant backbone.

The DA3 head / camera decoder are constructed from DA3's own yaml config (random init)
and then filled with the weights saved by `evaluate.py --export`.
"""
from __future__ import annotations

import torch

import kd_utils  # noqa: F401  (sys.path setup)
from student_models.da3_student import build_student


def load_standalone(path: str, map_location="cpu"):
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.model.da3 import DepthAnything3Net
    from depth_anything_3.registry import MODEL_REGISTRY

    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = load_config(MODEL_REGISTRY[ck["teacher_model_name"]])
    head = create_object(cfg.head)
    head.load_state_dict(ck["head"])
    cam_dec = cam_enc = None
    if ck.get("cam_dec") is not None and "cam_dec" in cfg:
        cam_dec = create_object(cfg.cam_dec)
        cam_dec.load_state_dict(ck["cam_dec"])
    if ck.get("cam_enc") is not None and "cam_enc" in cfg:
        cam_enc = create_object(cfg.cam_enc)
        cam_enc.load_state_dict(ck["cam_enc"])

    scfg = dict(ck["student_config"])
    tdim = scfg.pop("teacher_dim")
    student = build_student(teacher_dim=tdim, pretrained_encoder=False,
                            encoder_factory=ck["encoder_factory"], **scfg)
    student.load_state_dict(ck["student"])
    net = DepthAnything3Net(net=student, head=head, cam_dec=cam_dec, cam_enc=cam_enc).eval()
    return net, ck
