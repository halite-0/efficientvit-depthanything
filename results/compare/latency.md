# CPU latency, views mode: one scene with N views per forward pass

700x700, fp32, 8 threads (AMD EPYC 9474F), depth-only head. Per-image forward time in seconds (backbone + head; loading and preprocessing excluded); in brackets, speedup over DA3-GIANT at the same N.

| model | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|
| RepViT-M1.5 | 2.09 s (6.6x) | 1.72 s (8.1x) | 1.58 s (10.0x) | 1.58 s (11.9x) | 1.58 s (16.5x) |
| TinyViT | 2.26 s (6.1x) | 1.66 s (8.4x) | 1.62 s (9.8x) | 1.56 s (12.0x) | 1.72 s (15.2x) |
| DA3-GIANT (teacher) | 13.86 s | 13.92 s | 15.90 s | 18.76 s | 26.04 s |

All models: scene 400 only (first N frames). RepViT: median of 3-5 repeats, channels_last; TinyViT and DA3-GIANT: one timed run; FastViT: not available yet.
