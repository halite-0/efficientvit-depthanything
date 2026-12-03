# CPU latency, views mode: one scene with N views per forward pass

700x700, fp32, 8 threads (AMD EPYC 9474F), depth-only head. Per-image forward time in seconds (backbone + head; loading and preprocessing excluded); in brackets, speedup over DA3-GIANT at the same N.

| model | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|
| RepViT-M1.5 | 2.09 s (6.4x) | 1.72 s (8.1x) | 1.58 s (10.3x) | 1.58 s (12.0x) | 1.58 s (16.5x) |
| TinyViT | 1.98 s (6.8x) | 1.68 s (8.4x) | 1.50 s (10.9x) | 1.54 s (12.3x) | 1.71 s (15.3x) |
| DA3-GIANT (teacher) | 13.42 s | 14.03 s | 16.27 s | 18.91 s | 26.12 s |

RepViT is the student at scene 400 only (channels_last); TinyViT and DA3-GIANT are medians over 10 scenes; FastViT is not available yet.
