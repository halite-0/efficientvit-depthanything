#!/usr/bin/env python3
"""Smoke-test the existing TinyViT wrapper's five-dimensional interface."""
import argparse
import importlib
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-factory", default="student_models.tinyvit_encoder:build_tinyvit_encoder")
    p.add_argument("--device", default="cpu")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--views", type=int, default=2)
    args = p.parse_args()

    module_name, function_name = args.encoder_factory.split(":")
    factory = getattr(importlib.import_module(module_name), function_name)
    encoder = factory(pretrained=True).to(args.device).eval()
    x = torch.randn(1, args.views, 3, args.height, args.width, device=args.device)
    with torch.inference_mode():
        features = encoder(x)
    for i, feature in enumerate(features):
        print(f"stage {i}: {tuple(feature.shape)}")
    expected = [192, 384, 576, 576]
    actual = [int(x.shape[2]) for x in features]
    if actual != expected:
        raise SystemExit(f"Channel mismatch: expected {expected}, got {actual}")
    if any(x.ndim != 5 for x in features):
        raise SystemExit("Expected [B,V,C,H,W] outputs from the current project wrapper.")
    print("TinyViT wrapper interface OK.")


if __name__ == "__main__":
    main()
