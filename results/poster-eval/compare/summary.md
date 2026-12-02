# Model comparison: 200 frames, 10 scenes

Per-image median scaling; mean over images; 95% CI resamples scenes.

| model | AbsRel vs GT ↓ | 95% CI | RMSE (m) ↓ | δ1 ↑ | AbsRel vs DA3 ↓ | ΔAbsRel vs tinyvit | win rate vs tinyvit | ms / image |
|---|---|---|---|---|---|---|---|---|
| da3 | 0.1732 | [0.1521, 0.2035] | 0.6687 | 0.7406 | - | -0.0049 | 0.6200 | 85.0532 |
| tinyvit | 0.1781 | [0.1574, 0.2035] | 0.7003 | 0.7156 | 0.1104 | - | - | 26.2706 |

ΔAbsRel < 0 = better than tinyvit; win rate = share of images where the model's AbsRel is lower than tinyvit's. Latency only comparable on the same hardware and settings.
