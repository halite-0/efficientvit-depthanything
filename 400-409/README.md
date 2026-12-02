# FastViT-SA12 on the shared test scenes (ASE 400-409)

Final FastViT-SA12 student (`runs/sa12_10ep/best.pt`, update 6440), distilled from DA3-GIANT. Only DA3's encoder was replaced; its depth head is frozen and shared by both models. These scenes weren't used for training, validation or choosing the model.

## Test images

- ASE scenes 400-409 (ASE's training set download), the **first 20 frames** of each scene (frame IDs 0-19): **200 images**
- 700x700, undistorted to a pinhole camera, rotated upright, ground truth converted to z-depth in meters
- Each image is its own single-view scene
- `per_image.csv` lists every scene and frame ID with its metrics

## Accuracy (200 images)

Per-image median scaling, averaged over images. Depth-only head for both models, fused student, bf16 encoders on an L40S.

| Comparison | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---|---|
| DA3 vs. ground truth | 0.0096 | 0.0696 m | 0.9969 |
| **Student vs. ground truth** | **0.0314** | **0.1510 m** | **0.9866** |
| Student vs. DA3 | 0.0289 | 0.0484 (DA3's scale) | 0.9892 |
| Student vs. DA3, no scaling | 0.0308 | 0.0443 (DA3's scale) | 0.9931 |

## Speed (time per image, 700x700)

Encoder and head are timed separately and added. The student's encoder time includes its adapters. Times don't include loading images.

| Device | Batch | DA3 encoder | Student encoder | Depth-only head | Full head | Encoder speedup | Speedup, depth-only head | Speedup, full head |
|---|---|---|---|---|---|---|---|---|
| NVIDIA L40S (bf16 encoders, fp32 head) | 1 | 74.6 ms | 4.9 ms | 16.2 ms | 33.1 ms | 15.4× | **4.3×** | 2.8× |
| NVIDIA L40S (bf16 encoders, fp32 head) | 49 | 85.7 ms | 3.9 ms | 15.3 ms | 33.6 ms | 21.8× | **5.3×** | 3.2× |
| AMD EPYC 9474F, 8 threads (fp32) | 1 | 16.8 s | 0.21 s | 1.75 s | 3.88 s | 81.1× | **9.5×** | 5.1× |

GPU times use 49 of the 200 images, and CPU times use 10 (one from each scene). Medians of at least 10 runs after 2 warmup runs.

## Files

- `results.json`: accuracy, settings and the list of scenes
- `per_image.csv`: metrics for each image
- `speed_gpu.json`, `speed_cpu.json`: speed tests, including the images used
- `figures/`: accuracy, error by image, depth maps chosen by student error percentile, and GPU and CPU speed

## Notes

- The DA3 paper lists ASE as training data, so DA3 may have seen these scenes.
- The first 20 frames of each video are similar to each other, so this is a small test of 10 scenes.
- Compare CPU times only on the same CPU model and thread count.

Dataset: [Aria Synthetic Environments Dataset, Meta Reality Labs-R](https://www.projectaria.com/datasets/ase/)
