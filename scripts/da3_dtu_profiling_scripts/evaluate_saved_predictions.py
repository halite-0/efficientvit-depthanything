#!/usr/bin/env python3
"""Evaluate predicted depth .npy files against matching GT .npy files."""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def metrics(pred, gt):
    p=np.asarray(pred,dtype=np.float64).squeeze()
    g=np.asarray(gt,dtype=np.float64).squeeze()
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch pred={p.shape}, gt={g.shape}; resize/alignment must be explicit")
    mask=np.isfinite(p)&np.isfinite(g)&(p>0)&(g>0)
    if mask.sum()==0: raise ValueError("no common finite positive pixels")
    p=p[mask]; g=g[mask]
    # These are direct metrics; do not silently scale-align predictions.
    absrel=np.mean(np.abs(p-g)/g)
    rmse=np.sqrt(np.mean((p-g)**2))
    ratio=np.maximum(p/g,g/p)
    return {"valid_pixels":int(mask.sum()),"valid_fraction":float(mask.mean()),
            "AbsRel":float(absrel),"RMSE":float(rmse),
            "delta1":float(np.mean(ratio<1.25)),
            "delta2":float(np.mean(ratio<1.25**2)),
            "delta3":float(np.mean(ratio<1.25**3))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pred-dir",required=True)
    ap.add_argument("--gt-dir",required=True)
    ap.add_argument("--output-dir",default="~/orcd/scratch/da3/dtu49_profile/geometry")
    args=ap.parse_args()
    predroot=Path(os.path.expanduser(args.pred_dir)); gtroot=Path(os.path.expanduser(args.gt_dir))
    out=Path(os.path.expanduser(args.output_dir)); plotdir=out.parent/"plots"/"phase4_geometry"
    out.mkdir(parents=True,exist_ok=True); plotdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pp in sorted(predroot.rglob("*.npy")):
        if pp.name in {"depth.npy"} or pp.name.endswith("_depth.npy"):
            gp=gtroot/pp.name
            if not gp.exists():
                # Look for same relative path under GT directory.
                gp=gtroot/pp.relative_to(predroot)
            if not gp.exists():
                print("No GT match:",pp.name); continue
            try: rows.append({"scene":pp.parent.name,"file":pp.name,**metrics(np.load(pp),np.load(gp))})
            except Exception as e: print("Skip",pp,e)
    if not rows: raise SystemExit("No matching prediction/GT .npy pairs found.")
    df=pd.DataFrame(rows); df.to_csv(out/"depth_metrics.csv",index=False)
    print(df.describe(include="all").to_string())
    for metric in ("AbsRel","RMSE","delta1"):
        plt.figure(figsize=(8,4)); plt.bar(range(len(df)),df[metric])
        plt.xticks(range(len(df)),df.scene,rotation=75,ha="right")
        plt.ylabel(metric); plt.title(f"Per-scene {metric}")
        plt.tight_layout(); plt.savefig(plotdir/f"{metric.lower()}_per_scene.png",dpi=160); plt.close()
    print("Metrics:",out/"depth_metrics.csv")
    print("Plots:",plotdir)
    print("Protocol warning: ensure GT units, masks, crop, alignment and scene split match before interpreting/comparing scores.")

if __name__=="__main__": main()
