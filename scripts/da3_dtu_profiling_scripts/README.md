# DA3 / DTU-49 quick profiling scripts

These scripts are designed for the current paths:

- Dataset ZIP: `~/orcd/scratch/da3/datasets/DTU/dtu.zip`
- DA3 repository: `~/Desktop/tinyml/efficientvit-depthanything/Depth-Anything-3`
- Output: `~/orcd/scratch/da3/dtu49_profile`

They deliberately start with ZIP inspection and image-only profiling. DTU releases differ in layout; camera parsing and benchmark evaluation must use the actual files/protocol found in your ZIP rather than assuming a particular HF packaging.

## 0. Install lightweight profiling dependencies

Activate the environment you intend to use, then from the DA3 repository:

```bash
conda activate da3
cd ~/Desktop/tinyml/efficientvit-depthanything/Depth-Anything-3
python -m pip install -r ../requirements-profiling.txt
```

If you keep these scripts elsewhere, pass the full path to `requirements-profiling.txt`.

Check:

```bash
python -c "import numpy, PIL, pandas, matplotlib; print('profiling deps OK')"
```

## 1. Copy scripts into your project

Unzip this bundle into your project root, or copy the `.py` files there. Then:

```bash
cd ~/Desktop/tinyml/efficientvit-depthanything/Depth-Anything-3
```

## 2. Phase 1: inspect the archive and inventory images

```bash
python profile_dtu_zip.py
```

This reads the ZIP without extracting it, inventories image dimensions and basic image statistics, and writes:

- `archive_files.csv`
- `image_inventory.csv`
- `dataset_summary.txt`
- plots under `plots/phase1_dataset/`

For a quick run, image sampling is configurable:

```bash
python profile_dtu_zip.py --max-images 0
```

`0` means all images. The first run defaults to all images.

## 3. Phase 2: camera metadata inventory

```bash
python profile_dtu_cameras.py
```

This searches extracted files and the ZIP for likely camera calibration files (`*_cam.txt`, `.npz`, `.json`, etc.), records their paths and parse status, and attempts to parse the common DTU text camera format. It does not claim camera overlap unless it has valid extrinsics.

If your archive contains camera files in an unusual format, inspect `archive_files.csv` and adapt the parser after confirming the layout.

## 4. Phase 3: DA3-Giant baseline + prediction saving

Run this only after confirming the correct image grouping and evaluation split. For an initial smoke test, select a few images explicitly:

```bash
python run_da3_baseline.py \
  --model depth-anything/DA3-GIANT \
  --images /path/to/view1.png /path/to/view2.png \
  --output-dir ~/orcd/scratch/da3/dtu49_profile/predictions/smoke
```

The script uses the public `DepthAnything3.from_pretrained(...).inference(...)` API, saves available prediction arrays, and records latency/memory. If your installed DA3 revision has a different inference signature, it prints the callable signature and exits with an actionable error rather than silently benchmarking a wrong call.

Important: `--images` must point to extracted image files. It is not safe to infer multi-view groups just from ZIP ordering. Use the inventory and archive listing first.

## 5. Phase 4: geometry evaluation

There is no universally correct DTU metric without knowing which DTU-49 HF packaging and ground-truth files you have. `evaluate_saved_predictions.py` therefore provides a safe first-pass evaluator for saved depth arrays **only when you provide a matching ground-truth depth array for each prediction**. It computes AbsRel, RMSE, and delta thresholds over finite positive pixels.

Example:

```bash
python evaluate_saved_predictions.py \
  --pred-dir ~/orcd/scratch/da3/dtu49_profile/predictions \
  --gt-dir /path/to/ground_truth_depth_npy \
  --output-dir ~/orcd/scratch/da3/dtu49_profile/geometry
```

Do not compare these numbers with published DTU benchmark scores unless you reproduce the same split, masks, alignment, units, and metric protocol.

## Output organization

All plots are saved in:

`~/orcd/scratch/da3/dtu49_profile/plots/`

- `phase1_dataset/`: resolution, brightness, sharpness, image counts
- `phase2_cameras/`: camera centers/baseline distributions when parseable
- `phase3_performance/`: latency and memory plots
- `phase4_geometry/`: depth metric plots

Large predictions and logs are kept on scratch, not in your home directory.
