
import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from collections import Counter

ROOT = Path(os.path.expanduser("~/orcd/scratch/da3/datasets/DTU"))

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

records = []

for path in ROOT.rglob("*"):
    if path.suffix.lower() not in EXTENSIONS:
        continue

    try:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img)

        h, w = arr.shape[:2]
        gray = np.asarray(img.convert("L"), dtype=np.float32)

        # Approximate image sharpness
        lap = (
            -4 * gray
            + np.roll(gray, 1, axis=0)
            + np.roll(gray, -1, axis=0)
            + np.roll(gray, 1, axis=1)
            + np.roll(gray, -1, axis=1)
        )

        records.append({
            "path": str(path),
            "scene": path.parent.name,
            "width": w,
            "height": h,
            "megapixels": w * h / 1e6,
            "aspect_ratio": w / h,
            "mean_brightness": gray.mean(),
            "brightness_std": gray.std(),
            "sharpness": lap.var(),
            "r_mean": arr[:, :, 0].mean(),
            "g_mean": arr[:, :, 1].mean(),
            "b_mean": arr[:, :, 2].mean(),
        })

    except Exception as e:
        print("Failed:", path, e)

df = pd.DataFrame(records)
df.to_csv("dtu_image_inventory.csv", index=False)

print("\nImage count:", len(df))
print("Scene count:", df.scene.nunique())

print("\nResolution distribution:")
print(df.groupby(["width", "height"]).size())

print("\nStatistics:")
print(df.describe().round(3))

print("\nImages per scene:")
print(df.groupby("scene").size().describe())

print("\nLowest sharpness images:")
print(df.nsmallest(15, "sharpness")[
    ["path", "sharpness", "width", "height"]
])

print("\nSaved dtu_image_inventory.csv")

