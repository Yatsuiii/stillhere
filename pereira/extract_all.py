"""Extract features for every model once over all 627 sentences and save per-experiment slices where run.py's cache looks for them.
Touches no brain data. Usage: python extract_all.py NC_PATH OUT_ROOT"""
import os, sys
import numpy as np
import xarray as xr
import features

nc, root = sys.argv[1], sys.argv[2]
ds = xr.open_dataset(nc)
exp = ds["experiment"].values; sent = ds["sentence"].values
for m in features.MODELS:
    done = all(os.path.exists(os.path.join(root, e, "features", f"{m}.npy")) for e in ("243sentences", "384sentences"))
    if done:
        print("have", m, flush=True); continue
    arr = features.extract(m, [str(s) for s in sent], device="cuda")
    for e in ("243sentences", "384sentences"):
        sel = exp == e; d = os.path.join(root, e, "features"); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"{m}.npy"), arr[:, sel]); open(os.path.join(d, f"{m}.sentences.txt"), "w").write("\n".join(str(s) for s in sent[sel]))
    print("done", m, arr.shape, flush=True)
