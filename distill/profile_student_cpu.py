"""Why is the RepViT student's CPU backbone time non-monotonic in batch size (B=2,4 slow, B>=8 fast)? Student only, no teacher.
Prints every individual call time (ms) so noise vs a systematic effect is visible. 700x700, fp32, random input (timing is content-independent).

  python -m distill.profile_student_cpu --ckpt runs/stage1_s320/last.pt         (CPU job: run_profile_student.sh)

A  full student(x), x = (B,1,3,H,W)           as in the latency eval
B  trunk only (timm RepViT, x = (B,3,H,W))     is it the convolutions?
C  A with channels_last inputs/weights
D  A with the oneDNN (mkldnn) backend disabled
E  A in the order 1,2,4,8,2,4,1               does the time depend on which shapes ran before?
"""
from __future__ import annotations

import argparse
import statistics as S
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill.models import RepViTStudent  # noqa: E402


def calls(fn, n=8, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(1000 * (time.perf_counter() - t))
    return ts


def fmt(ts):
    return f"median {S.median(ts):7.0f} ms | " + " ".join(f"{t:6.0f}" for t in ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--size", type=int, default=700)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    out_dim = ck["student"]["patch_proj.0.weight"].shape[0]
    st = RepViTStudent(out_dim, 4, ta["student"], pretrained=False, dim=ta["dim"], xview=False)
    st.load_state_dict(ck["student"]); st.eval().reparameterize()
    print(f"threads {torch.get_num_threads()}  interop {torch.get_num_interop_threads()}  mkldnn {torch.backends.mkldnn.is_available()}  torch {torch.__version__}", flush=True)
    S_ = a.size
    x5 = lambda B: torch.randn(B, 1, 3, S_, S_)

    with torch.inference_mode():
        for tag, fn_of in [("A full student", lambda B: (lambda x: lambda: st(x))(x5(B))),
                           ("B trunk only ", lambda B: (lambda x: lambda: st.trunk(x))(x5(B)[:, 0]))]:
            print(f"\n== {tag}")
            for B in a.batches:
                print(f"  B={B:<2d} {fmt(calls(fn_of(B)))}", flush=True)

        print("\n== C full student, channels_last")
        st_cl = st.to(memory_format=torch.channels_last)
        for B in a.batches:
            x = x5(B)
            f = lambda: st_cl(x)           # 5D input cannot be channels_last; the student flattens it internally
            print(f"  B={B:<2d} {fmt(calls(f))}", flush=True)
        st.to(memory_format=torch.contiguous_format)

        print("\n== D full student, mkldnn disabled")
        with torch.backends.mkldnn.flags(enabled=False):
            for B in a.batches:
                x = x5(B)
                print(f"  B={B:<2d} {fmt(calls(lambda: st(x), n=4, warm=2))}", flush=True)

        print("\n== E order effect (full student, 5 calls each, no extra warmup)")
        for B in [1, 2, 4, 8, 2, 4, 1]:
            x = x5(B)
            print(f"  B={B:<2d} {fmt(calls(lambda: st(x), n=5, warm=0))}", flush=True)


if __name__ == "__main__":
    main()
