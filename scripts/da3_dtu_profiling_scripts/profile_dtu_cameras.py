#!/usr/bin/env python3
"""Find and parse common DTU camera text files; report what the archive contains."""
import argparse, os, zipfile, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_ZIP = "~/orcd/scratch/da3/datasets/DTU/dtu.zip"
DEFAULT_OUT = "~/orcd/scratch/da3/dtu49_profile"

CAM_HINTS = ("_cam.txt", "camera", "intrinsic", "extrinsic", ".npz")

def parse_common_dtu_text(text):
    # Common MVSNet DTU format: extrinsic 4x4, blank, intrinsic 3x3,
    # then optional depth interval line. Handles leading labels if present.
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    nums = []
    for line in lines:
        vals = re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", line)
        if vals:
            nums.extend(float(v) for v in vals)
    if len(nums) < 25:
        raise ValueError(f"Expected >=25 numeric values, found {len(nums)}")
    ext = np.array(nums[:16], dtype=float).reshape(4,4)
    intr = np.array(nums[16:25], dtype=float).reshape(3,3)
    R, t = ext[:3,:3], ext[:3,3]
    center = -R.T @ t
    return intr, ext, center

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--output-dir", default=DEFAULT_OUT)
    ap.add_argument("--extracted-root", default="",
                    help="Optional extracted dataset root; searches this as well as ZIP")
    args=ap.parse_args()
    zipp=Path(os.path.expanduser(args.zip)); out=Path(os.path.expanduser(args.output_dir))
    plotdir=out/"plots"/"phase2_cameras"; plotdir.mkdir(parents=True,exist_ok=True)
    candidates=[]
    if args.extracted_root:
        root=Path(os.path.expanduser(args.extracted_root))
        for p in root.rglob("*"):
            if p.is_file() and any(h in p.name.lower() for h in CAM_HINTS):
                try: candidates.append((str(p),p.read_text(errors="ignore")))
                except Exception: pass
    if zipp.exists():
        with zipfile.ZipFile(zipp) as zf:
            for n in zf.namelist():
                low=n.lower()
                if any(h in Path(n).name.lower() for h in CAM_HINTS):
                    try:
                        data=zf.read(n)
                        if n.lower().endswith(".npz"):
                            candidates.append((n, None))
                        else:
                            candidates.append((n,data.decode("utf-8",errors="ignore")))
                    except Exception: pass
    rows=[]; centers=[]
    for name, content in candidates:
        row={"path":name,"parsed":False,"format":Path(name).suffix.lower(),"error":""}
        if content is not None and Path(name).suffix.lower() in {".txt",".cam"}:
            try:
                K,T,C=parse_common_dtu_text(content)
                row.update({"parsed":True,"fx":K[0,0],"fy":K[1,1],
                            "cx":K[0,2],"cy":K[1,2],
                            "camera_x":C[0],"camera_y":C[1],"camera_z":C[2],
                            "rotation_det":np.linalg.det(T[:3,:3])})
                centers.append(C)
            except Exception as e: row["error"]=str(e)
        else:
            row["error"]="Found candidate; parser not implemented for this format"
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"camera_inventory.csv",index=False)
    print(f"Camera-like files found: {len(candidates)}")
    print(f"Common DTU text files parsed: {sum(r['parsed'] for r in rows)}")
    if centers:
        C=np.asarray(centers)
        # Avoid mixing coordinate frames across scenes. Infer scene key from path.
        center_rows=[]
        for row in rows:
            if row.get("parsed"):
                parts=Path(row["path"]).parts
                scene=next((p for p in parts if "scan" in p.lower()), parts[-2] if len(parts)>1 else "unknown")
                center_rows.append({"scene":scene,"x":row["camera_x"],"y":row["camera_y"],"z":row["camera_z"]})
        cdf=pd.DataFrame(center_rows)
        cdf.to_csv(out/"camera_centers.csv",index=False)
        all_d=[]
        for scene, group in cdf.groupby("scene"):
            C=group[["x","y","z"]].to_numpy()
            if len(C)>1:
                delta=C[:,None,:]-C[None,:,:]
                d=np.linalg.norm(delta,axis=-1)[np.triu_indices(len(C),k=1)]
                all_d.extend(d.tolist())
        if all_d:
            plt.figure(figsize=(7,4)); plt.hist(all_d,bins=40)
            plt.xlabel("Camera-center distance (coordinate units)")
            plt.ylabel("Camera pairs"); plt.title("Within-scene camera baseline distribution")
            plt.tight_layout(); plt.savefig(plotdir/"camera_baselines.png",dpi=160); plt.close()
        print("Baselines are calculated within inferred scene groups only; verify scene parsing.")
    else:
        print("No camera centers parsed. Inspect camera_inventory.csv and archive_files.csv.")
    print(f"Report: {out}")

if __name__=="__main__": main()
