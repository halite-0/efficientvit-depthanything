#!/usr/bin/env python3
"""Inventory a DTU ZIP without extracting it; save CSVs and dataset plots."""
import argparse, os, zipfile, json, math, statistics
from pathlib import Path
from collections import Counter, defaultdict

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from PIL import Image
except ImportError as e:
    raise SystemExit(
        f"Missing dependency: {e}\n"
        "Install with: python -m pip install numpy Pillow pandas matplotlib"
    )

DEFAULT_ZIP = "~/orcd/scratch/da3/datasets/DTU/dtu.zip"
DEFAULT_OUT = "~/orcd/scratch/da3/dtu49_profile"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--output-dir", default=DEFAULT_OUT)
    ap.add_argument("--max-images", type=int, default=0,
                    help="0 = all images; otherwise inspect at most this many")
    args = ap.parse_args()
    zip_path = Path(os.path.expanduser(args.zip))
    out = Path(os.path.expanduser(args.output_dir))
    plotdir = out / "plots" / "phase1_dataset"
    plotdir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        raise SystemExit(f"ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        archive_rows = [{
            "path": i.filename, "size_bytes": i.file_size,
            "compressed_bytes": i.compress_size,
            "suffix": Path(i.filename).suffix.lower()
        } for i in infos]
        pd.DataFrame(archive_rows).to_csv(out / "archive_files.csv", index=False)

        images = [i for i in infos if Path(i.filename).suffix.lower() in IMAGE_EXTS]
        if args.max_images > 0:
            images = images[:args.max_images]

        rows, failures = [], []
        for idx, info in enumerate(images, 1):
            try:
                with zf.open(info) as f:
                    img = Image.open(f).convert("RGB")
                    img.load()
                arr = np.asarray(img)
                gray = np.asarray(img.convert("L"), dtype=np.float32)
                # Variance of Laplacian; a rough blur/texture proxy, not a quality label.
                lap = (-4 * gray + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
                       + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
                parts = Path(info.filename).parts
                scene = next((p for p in parts if "scan" in p.lower()), None)
                if scene is None:
                    scene = parts[-2] if len(parts) > 1 else "root"
                rows.append({
                    "path": info.filename, "scene": scene,
                    "width": img.width, "height": img.height,
                    "megapixels": img.width * img.height / 1e6,
                    "aspect_ratio": img.width / img.height,
                    "brightness_mean": float(gray.mean()),
                    "brightness_std": float(gray.std()),
                    "sharpness_laplacian_var": float(lap.var()),
                    "r_mean": float(arr[:,:,0].mean()),
                    "g_mean": float(arr[:,:,1].mean()),
                    "b_mean": float(arr[:,:,2].mean()),
                    "file_bytes": info.file_size
                })
            except Exception as e:
                failures.append({"path": info.filename, "error": str(e)})
            if idx % 250 == 0:
                print(f"Inspected {idx}/{len(images)} images")

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No readable images found. Inspect archive_files.csv and ZIP layout.")
    df.to_csv(out / "image_inventory.csv", index=False)
    pd.DataFrame(failures).to_csv(out / "image_read_failures.csv", index=False)

    scene_counts = df.groupby("scene").size().sort_values(ascending=False)
    with open(out / "dataset_summary.txt", "w") as f:
        f.write(f"ZIP: {zip_path}\n")
        f.write(f"Images inspected: {len(df)}\n")
        f.write(f"Scenes inferred from paths: {df.scene.nunique()}\n")
        f.write(f"Image read failures: {len(failures)}\n\n")
        f.write("Resolution counts:\n")
        f.write(df.groupby(["width","height"]).size().to_string())
        f.write("\n\nNumeric summary:\n")
        f.write(df[["width","height","megapixels","aspect_ratio",
                    "brightness_mean","brightness_std",
                    "sharpness_laplacian_var"]].describe().to_string())
        f.write("\n\nImages per inferred scene:\n")
        f.write(scene_counts.to_string())

    plt.figure(figsize=(8,5))
    plt.scatter(df.width, df.height, c=df.megapixels, alpha=.55)
    plt.xlabel("Width (px)"); plt.ylabel("Height (px)")
    plt.title("DTU image resolution distribution")
    plt.tight_layout(); plt.savefig(plotdir/"resolution_scatter.png", dpi=160); plt.close()

    plt.figure(figsize=(8,5))
    df.megapixels.hist(bins=30)
    plt.xlabel("Megapixels"); plt.ylabel("Images")
    plt.title("Image size distribution")
    plt.tight_layout(); plt.savefig(plotdir/"megapixels_hist.png", dpi=160); plt.close()

    fig, ax = plt.subplots(1,2,figsize=(11,4))
    df.brightness_mean.hist(bins=30, ax=ax[0]); ax[0].set_title("Mean brightness")
    np.log1p(df.sharpness_laplacian_var).hist(bins=30, ax=ax[1])
    ax[1].set_title("Log(1 + Laplacian variance)")
    fig.tight_layout(); fig.savefig(plotdir/"brightness_sharpness.png", dpi=160); plt.close(fig)

    plt.figure(figsize=(max(9, len(scene_counts)*.22),5))
    scene_counts.plot(kind="bar")
    plt.ylabel("Image count"); plt.title("Images per inferred scene")
    plt.tight_layout(); plt.savefig(plotdir/"images_per_scene.png", dpi=160); plt.close()

    print(f"\nDone. Images: {len(df)}; scenes inferred: {df.scene.nunique()}")
    print(f"CSV/report: {out}")
    print(f"Plots: {plotdir}")

if __name__ == "__main__":
    main()
