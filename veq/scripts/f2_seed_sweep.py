"""Dev check for PREREG section 4: the group shift test on F1/F2/F3 forecasts, and how often F2-type forecasts (word rate plus
noise, seeds 100-299) pass the section 3 per-person Wilcoxon vs the group shift test. Synthetic world from tests/conftest.py."""
import sys, numpy as np
import pathlib; _h = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_h / "src"), str(_h / "tests")]
import conftest, veq
from veq.core import clean, _projector, _fz
w = conftest.world.__wrapped__()
T=w["T"]; subs=sorted(w["bold"])
def group_z(pred, ms=15):
    P = clean(pred if pred.ndim==2 else np.tile(pred,(4,1)), 1.5)
    base=[clean(np.tile(b,(4,1)),1.5).mean(0,keepdims=True) for b in w["baselines"].values()]
    H=_projector(base,T)
    shifts=np.r_[0,np.arange(ms,T-ms+1)]; idx=(np.arange(T)[None]-shifts[:,None])%T
    Xs=P[:,idx].transpose(1,0,2); Xr=Xs-Xs@H
    s=np.mean([_fz((y:=clean(w["bold"][k],1.5))-y@H, Xr) for k in subs],0)
    return (s[0]-s[1:].mean())/s[1:].std()
p=w["p"]
for name,seed,f in [("F2",2,lambda r: np.tile(w["W"],(p,1))+0.1*r.standard_normal((p,T))),
                    ("F1",1,lambda r: r.standard_normal((p,T))),
                    ("F3",3,lambda r: w["S"]+0.5*r.standard_normal((p,T))),
                    ("F4lo",4,lambda r: w["S"]+3*r.standard_normal((p,T)))]:
    print(name, round(group_z(f(np.random.default_rng(seed))),2))
# false positive rate of F2-type forecasts over many seeds
zs=[group_z(np.tile(w["W"],(p,1))+0.1*np.random.default_rng(100+i).standard_normal((p,T))) for i in range(200)]
print("F2 seeds: frac>1.645", np.mean(np.array(zs)>1.645), "mean", np.mean(zs))
from veq.core import gauge, _wilcoxon_greater
base=[clean(np.tile(b,(4,1)),1.5).mean(0,keepdims=True) for b in w["baselines"].values()]
H=_projector(base,T); Bc={k:clean(w["bold"][k],1.5) for k in subs}
old=[]
for i in range(200):
    P=clean(np.tile(w["W"],(p,1))+0.1*np.random.default_rng(100+i).standard_normal((p,T)),1.5)
    old.append(_wilcoxon_greater([gauge(Bc[k],P,H,15)[0] for k in subs])<0.05)
print("old per-person Wilcoxon rule, F2-type seeds: frac p<.05", np.mean(old))
