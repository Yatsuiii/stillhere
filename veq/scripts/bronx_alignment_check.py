import sys, json, glob, numpy as np, soundfile as sf, csv
sys.path.insert(0, "/home/claude/stillhere/veq/src")
import veq
from veq.regressors import hrf_regressor, word_rate_per_second, envelope_per_second
D="/tmp/claude-0/nar/data"; m=np.load(f"{D}/ridge.npz"); areas=m["areas"]
X={f:np.load(f)[areas] for f in sorted(glob.glob(f"{D}/test/sub-*.npy"))}
C={k:veq.clean(v,1.5,0.01) for k,v in X.items()}
G=np.mean(list(C.values()),0)
# leave-one-out ISC in scored areas
isc=np.mean([[np.corrcoef(c[i], (G*len(C)-c[i])[i] if False else (G*len(C)-c)[i])[0,1] for i in range(len(areas))] for c in C.values()],0)
print("LOO ISC per area (first 10):", np.round(isc[:10],2), "mean", round(isc.mean(),3))
x,sr=sf.read("/tmp/claude-0/nar/dl/bronx.wav"); ws=[(r[1],float(r[2])) for r in csv.reader(open("/tmp/claude-0/nar/dl/bronx.csv")) if len(r)>=4 and r[2]]
on=[t for _,t in ws]; T=390
for start in (-3.19, 0.0, 12.0):
    wr=hrf_regressor(word_rate_per_second(on,600),T,1.5,start=start); en=hrf_regressor(envelope_per_second(x,sr),T,1.5,start=start)
    r=lambda b: np.mean([np.corrcoef(G[i,8:365], b[8:365])[0,1] for i in range(len(areas))])
    print("audio start in scan", -start if start else 0, "s: group-mean r word_rate", round(r(wr),3), "envelope", round(r(en),3))
print("grid: stimulus time read at scan time t is t + s")
for s in np.arange(-18, 19, 1.5):
    wr=hrf_regressor(word_rate_per_second(on,600),T,1.5,start=s); en=hrf_regressor(envelope_per_second(x,sr),T,1.5,start=s)
    r=lambda b: np.mean([np.corrcoef(G[i,8:365], b[8:365])[0,1] for i in range(len(areas))])
    print(f"s {s:+.1f}  wr {r(wr):.3f}  env {r(en):.3f}")
