#!/usr/bin/env python3
"""Small DA3 inference benchmark; saves predictions and timing/memory metadata."""
import argparse, os, time, json, inspect
from pathlib import Path
import numpy as np
import torch

def to_numpy(x):
    if x is None: return None
    if hasattr(x, "detach"): return x.detach().float().cpu().numpy()
    return np.asarray(x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default="depth-anything/DA3-GIANT")
    ap.add_argument("--images",nargs="+",required=True)
    ap.add_argument("--output-dir",default="~/orcd/scratch/da3/dtu49_profile/predictions")
    ap.add_argument("--warmup",type=int,default=2)
    ap.add_argument("--repeats",type=int,default=5)
    args=ap.parse_args()
    out=Path(os.path.expanduser(args.output_dir)); out.mkdir(parents=True,exist_ok=True)
    images=[str(Path(os.path.expanduser(p)).resolve()) for p in args.images]
    missing=[p for p in images if not Path(p).is_file()]
    if missing: raise SystemExit("Missing image paths:\n"+"\n".join(missing))
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; request/use a GPU node.")
    from depth_anything_3.api import DepthAnything3
    print("Loading",args.model)
    model=DepthAnything3.from_pretrained(args.model).to("cuda").eval()
    fn=model.inference
    print("inference signature:",inspect.signature(fn))
    # DA3 API commonly accepts image=...; inspect and call the declared argument.
    params=inspect.signature(fn).parameters
    kwargs={}
    if "image" in params: kwargs["image"]=images
    elif "images" in params: kwargs["images"]=images
    else:
        raise SystemExit("Could not identify image/images argument. Check signature above and DA3 API revision.")
    def infer():
        with torch.inference_mode():
            return fn(**kwargs)
    for _ in range(args.warmup): infer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings=[]; pred=None
    for _ in range(args.repeats):
        torch.cuda.synchronize(); t=time.perf_counter()
        pred=infer()
        torch.cuda.synchronize(); timings.append(time.perf_counter()-t)
    meta={
        "model":args.model,"images":images,"num_views":len(images),
        "latency_seconds_mean":float(np.mean(timings)),
        "latency_seconds_median":float(np.median(timings)),
        "latency_seconds_std":float(np.std(timings)),
        "peak_allocated_gb":torch.cuda.max_memory_allocated()/1024**3,
        "peak_reserved_gb":torch.cuda.max_memory_reserved()/1024**3,
        "gpu":torch.cuda.get_device_name(),
        "torch":torch.__version__
    }
    # Save common prediction fields when exposed by the returned prediction object.
    saved=[]
    for field in ("depth","confidence","extrinsics","intrinsics","camera_poses","points"):
        value=getattr(pred,field,None)
        if value is not None:
            arr=to_numpy(value)
            np.save(out/f"{field}.npy",arr)
            meta[field+"_shape"]=list(arr.shape)
            saved.append(field)
    with open(out/"benchmark.json","w") as f: json.dump(meta,f,indent=2)
    print(json.dumps(meta,indent=2))
    print("Saved fields:",saved)
    print("Output:",out)

if __name__=="__main__": main()
