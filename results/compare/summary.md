# Accuracy vs ground truth: ASE scenes 400-409, first 20 frames each (200 images)

Raw fisheye frames at 700x700, GT = raw ASE ray distance, per-image median scaling, 1 view. Mean over the 200 images; brackets = 95% CI from resampling the 10 scenes.

| model | AbsRel ↓ | δ1 ↑ | RMSE (m) ↓ | AbsRel median |
|---|---|---|---|---|
| RepViT-M1.5 | 0.196 [0.161, 0.239] | 0.700 [0.627, 0.764] | 0.768 [0.552, 0.998] | 0.175 |
| TinyViT | 0.178 [0.157, 0.203] | 0.716 [0.671, 0.756] | 0.700 [0.548, 0.863] | 0.159 |
| FastViT-SA12 | 0.283 [0.232, 0.335] | 0.551 [0.478, 0.627] | 1.069 [0.748, 1.401] | 0.242 |
| DA3-GIANT (teacher) | 0.173 [0.152, 0.204] | 0.741 [0.714, 0.767] | 0.669 [0.524, 0.824] | 0.152 |
