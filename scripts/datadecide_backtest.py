"""Frozen DataDecide external method replication, CPU only.
Run: python scripts/datadecide_backtest.py result.json
Requires numpy, scipy, pyarrow. No outcome-driven metric or split selection.
"""
import ast
import collections
import hashlib
import json
import math
import pathlib
import sys
import tempfile
import urllib.request
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import pyarrow.parquet as pq
from inventory_datadecide import REV, BASE, COLS

TASKS = ("arc_challenge", "arc_easy", "piqa", "boolq")
TRAIN = {"Dolma1.7", "C4"}
TEST = "DCLM-Baseline"
SHAS = [
    "c745c956fdbeeb6c77d0bfe83c7e05392ec7bd4c1ad2fe1687c45d3a299304b4",
    "8b877cbc1fcdecc2f15c49080421352565788cceb3b22b564321b016c56455d0",
    "3b2db4aca29e1dbeecaaf185e05cd72b2e741e9e31bbdb6e9abd3d514885d636",
    "0abd307c85707ad6f79bcc6a5b7e7ad9208ce0f71879ee37f77900b585e313b7",
]

def collect():
    rows = {}
    conflicts = set()
    counts = collections.Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for i, expected in enumerate(SHAS):
            name = f"train-{i:05d}-of-00004.parquet"
            p = pathlib.Path(tmp) / name
            with urllib.request.urlopen(BASE+name, timeout=120) as response, p.open("wb") as out:
                h = hashlib.sha256()
                while block := response.read(1024*1024):
                    out.write(block)
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError("source hash mismatch: "+name)
            for batch in pq.ParquetFile(p).iter_batches(batch_size=16384, columns=COLS):
                for r in batch.to_pylist():
                    if r["data"] not in TRAIN | {TEST} or r["task"] not in TASKS:
                        continue
                    counts["selected"] += 1
                    key = (r["data"],r["params"],r["seed"],r["chinchilla"],int(r["step"]),r["task"])
                    m = r["metrics"]
                    if isinstance(m,str):
                        try: m=json.loads(m)
                        except json.JSONDecodeError: m=ast.literal_eval(m)
                    v = (float(r["tokens"]),float(r["compute"]),float(m["acc_raw"]))
                    if not all(math.isfinite(x) for x in v) or v[0]<0 or v[1]<0 or not 0<=v[2]<=1:
                        raise ValueError("invalid selected row")
                    if key in rows:
                        counts["duplicates"]+=1
                        if rows[key]!=v: conflicts.add(key[:-1])
                    rows[key]=v
            p.unlink()
    panel = collections.defaultdict(dict)
    for k,v in rows.items():
        if k[:-1] not in conflicts:
            panel[k[:-1]][k[-1]]=v
    runs = collections.defaultdict(list)
    for k, d in panel.items():
        if set(d)!=set(TASKS):
            counts["incomplete"]+=1
            continue
        if len({d[t][:2] for t in TASKS})!=1:
            counts["inconsistent_metadata"]+=1
            continue
        tokens,compute=d[TASKS[0]][:2]
        label=k[1]
        size=float(label[:-1])*{"M":1e6,"B":1e9}[label[-1]]
        runs[k[:-1]].append({"step":k[-1],"size":size,"tokens":tokens,"compute":compute,
                              "x":tokens/size,"scores":[d[t][2] for t in TASKS]})
    counts["conflicting_checkpoints"]=len(conflicts)
    return runs, dict(counts)

def features(h, i):
    past=h[max(0,i-4):i+1]
    x=np.array([r["x"]-h[i]["x"] for r in past])/10
    y=np.array([r["scores"] for r in past])
    assert len(x)>=4 and np.all(np.diff(x)>0) and x[-1]==0
    linear=np.column_stack((np.ones(len(x)), x))
    quadratic=np.column_stack((linear,x*x))
    slope=np.linalg.lstsq(linear,y,rcond=None)[0][1]
    curve=2*np.linalg.lstsq(quadratic,y,rcond=None)[0][2]
    return slope,curve

def make_pairs(runs):
    train,test=[],[]
    coverage=collections.Counter()
    for run,h in sorted(runs.items()):
        h.sort(key=lambda r:r["step"])
        if any(a["x"]>=b["x"] for a,b in zip(h,h[1:])):
            coverage["nonmonotonic_runs"]+=1
            continue
        for i,o in enumerate(h):
            if i<3: continue
            d=next((q for q in h[i+1:] if q["x"]-o["x"]>=10),None)
            if d is None or d["x"]-o["x"]>12: continue
            if run[0] in TRAIN and d["x"]<=50: out=train
            elif run[0]==TEST and o["x"]>=50: out=test
            else: continue
            slope,curve=features(h,i)
            # Regression uses origin compute and nominal size only. No destination feature.
            # log1p permits initial zero compute; all rows share the 10 T/P horizon.
            base=[math.log1p(o["compute"]),math.log(o["size"]),o["x"]]
            target=o["scores"][0]
            prec=o["scores"][1:]
            item={"run":list(run),"size":o["size"],"origin_step":o["step"],
                  "destination_step":d["step"],"origin_x":o["x"],"destination_x":d["x"],
                  "y":d["scores"][0],"persistence":target,
                  "trend":float(np.clip(target+slope[0],0,1)),
                  "compute":base,"history":base+[target],
                  "static":base+[target]+prec,
                  "velocity":base+[target]+prec+list(slope[1:]),
                  "acceleration":base+[target]+prec+list(slope[1:])+list(curve[1:]),
                  "target_dynamics":base+[target]+prec+[slope[0],curve[0]],
                  "all":base+[target]+prec+[slope[0],curve[0]]+list(slope[1:])+list(curve[1:])}
            # Exact invariance to truncating all future feature observations.
            s2,c2=features(h[:i+1],i)
            if not np.array_equal(slope,s2) or not np.array_equal(curve,c2):
                raise AssertionError("future leakage")
            out.append(item)
            coverage[f"{run[0]}:{run[1]}"]+=1
    return train,test,dict(coverage)

def fit(train,test,key):
    x=np.array([r[key] for r in train])
    z=np.array([r[key] for r in test])
    mu=x.mean(axis=0); sd=x.std(axis=0); sd[sd==0]=1
    x=np.column_stack((np.ones(len(x)),(x-mu)/sd))
    z=np.column_stack((np.ones(len(z)),(z-mu)/sd))
    y=np.array([r["y"] for r in train])
    counts=collections.Counter(tuple(r["run"]) for r in train)
    w=np.array([1/counts[tuple(r["run"])]/len(counts) for r in train])
    def f(b):
        v=x@b
        return (float(w@(np.logaddexp(0,v)-y*v)+.005*(b[1:]@b[1:])),
                x.T@(w*(expit(v)-y)) + .01*np.r_[0,b[1:]])
    opt=minimize(f,np.zeros(x.shape[1]),jac=True,method="BFGS",options={"gtol":1e-9,"maxiter":1000})
    if np.linalg.norm(opt.jac)>1e-7: raise RuntimeError(str(opt.message))
    return expit(z@opt.x).tolist()

def summarize(train,test,coverage,counts):
    if len(train)<20 or len(test)<20: raise ValueError(f"insufficient pairs {len(train)} {len(test)} {coverage}")
    assert all(r["destination_x"]<=50 and r["run"][0] in TRAIN for r in train)
    assert all(r["origin_x"]>=50 and r["run"][0]==TEST for r in test)
    keys=["compute","history","static","velocity","acceleration","target_dynamics","all"]
    for key in keys:
        for r,p in zip(test,fit(train,test,key)): r[key+"_p"]=p
    for r in test:
        for key in ["persistence","trend"]: r[key+"_p"]=r[key]
    keys+=["persistence","trend"]
    y=np.array([r["y"] for r in test])
    sizes=sorted({r["size"] for r in test})
    size_vec=np.array([r["size"] for r in test])
    run_groups={s:collections.defaultdict(list) for s in sizes}
    for i,r in enumerate(test): run_groups[r["size"]][tuple(r["run"])].append(i)
    by_size={str(s):{} for s in sizes}; calibration={}; scores={}
    for k in keys:
        p=np.array([r[k+"_p"] for r in test])
        safe=np.clip(p,1e-8,1-1e-8)
        ll=-y*np.log(safe)-(1-y)*np.log1p(-safe)
        bs=y*(1-p)**2+(1-y)*p*p
        for s in sizes:
            for name,v in [("logloss",ll),("brier",bs)]:
                by_size[str(s)][k+"_"+name]=float(np.mean([v[idx].mean() for idx in run_groups[s].values()]))
        for name in ["logloss","brier"]:
            scores[k+"_"+name]=float(np.mean([by_size[str(s)][k+"_"+name] for s in sizes]))
        calibration[k]=[]
        for i in range(10):
            mask=np.minimum(9,np.floor(p*10))==i
            if mask.any():
                calibration[k].append({"bin":[i/10,(i+1)/10],"n":int(mask.sum()),"predicted":float(p[mask].mean()),"observed":float(y[mask].mean())})
    rng=np.random.default_rng(42)
    comparisons={}
    for a,b in [("history","static"),("static","velocity"),("velocity","acceleration"),("target_dynamics","all"),("persistence","all"),("trend","all"),("persistence","velocity")]:
        d=np.array([by_size[str(s)][a+"_logloss"]-by_size[str(s)][b+"_logloss"] for s in sizes])
        boot=d[rng.integers(0,len(sizes),(20000,len(sizes)))].mean(axis=1)
        comparisons[a+" minus "+b]={"mean":float(d.mean()),"size_bootstrap_95":np.quantile(boot,[.025,.975]).tolist(),
          "by_size":dict(zip(map(str,sizes),d.tolist())),
          "exploratory_log10_size_slope":float(np.polyfit(np.log10(sizes),d,1)[0]) if len(sizes)>1 else None}
    return {"revision":REV,"sha256":SHAS,"metric":"acc_raw","loss_available":False,
            "train_rows":len(train),"test_rows":len(test),"size_groups":len(sizes),"coverage":coverage,"collection":counts,
            "scores":scores,"by_size":by_size,"comparisons":comparisons,"calibration":calibration,
            "predictions":test,"warning":"No general corpus loss in raw task-level data; external method replication, not coefficient transfer. One held-out corpus; size bootstrap descriptive; adjacent origins and model runs dependent. Nominal parameter labels used; origin compute, not realized destination compute."}

def main():
    runs,counts=collect()
    train,test,coverage=make_pairs(runs)
    result=summarize(train,test,coverage,counts)
    pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "datadecide_backtest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in {"predictions","calibration","by_size"}},indent=2))

if __name__=="__main__": main()
