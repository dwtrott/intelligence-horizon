"""Frozen Olmo proxy backtest; exact coordinate gate before fitting.
See results/olmo_proxy_split_manifest.json. CPU only.
"""
import hashlib
import json
import math
import pathlib
import sys
import urllib.request

import numpy as np
from olmo_sampled_coverage import RUNS, METRICS, QUERY, fetch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/olmo_proxy_split_manifest.json"
COVERAGE = ROOT / "results/ci_olmo_sampled_coverage.json"
NAMES = ["target", "arithmetic", "validation_ce", "gold_math_bpb"]
EPS = 1e-6

def exact_tokens(project, run, steps):
    """Try bounded W&B sampledHistory windows; never assume window semantics."""
    key = METRICS["tokens"]
    out = {}
    for start in range(0, len(steps), 12):
        chunk = steps[start:start+12]
        specs = [json.dumps(dict(keys=["_step", key], samples=2,
                                 minStep=s, maxStep=s+1)) for s in chunk]
        body = json.dumps(dict(query=QUERY, variables=dict(project=project,
                          entity="ai2-llm", name=run, specs=specs))).encode()
        req = urllib.request.Request("https://api.wandb.ai/graphql", data=body,
                    headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon-exact-coordinate/1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            obj = json.load(resp)
        if obj.get("errors"):
            raise ValueError(str(obj["errors"])[:500])
        rows = obj["data"]["project"]["run"]["sampledHistory"]
        if len(rows) != len(chunk):
            raise ValueError("window result count differs from requested count")
        for s, window in zip(chunk, rows):
            if isinstance(window, str):
                window = json.loads(window)
            values = {r[key] for r in window if r.get("_step") == s
                      and type(r.get(key)) in (int, float) and math.isfinite(r[key])}
            if len(values) > 1:
                raise ValueError(f"conflicting token counts at {s}")
            if values:
                out[s] = values.pop()
    return out

def derivatives(steps, values, origin, horizon_steps):
    x = (np.asarray(steps, float)-origin)/horizon_steps
    y = np.asarray(values, float)
    assert len(x)==5 and np.all(np.diff(x)>0) and x[-1]==0
    linear = np.linalg.lstsq(np.column_stack((np.ones(5),x)), y, rcond=None)[0]
    quad = np.linalg.lstsq(np.column_stack((np.ones(5),x,x*x)), y, rcond=None)[0]
    return float(linear[1]), float(2*quad[2])

def build_pairs(points, seg, h):
    steps = sorted(points)
    delta = h // seg["batch_tokens"]
    assert h % seg["batch_tokens"] == 0
    rows = []
    for i, s in enumerate(steps):
        d = s + delta
        if i<4 or d not in points:
            continue
        split = None
        for kind in ("train", "test"):
            if kind+"_origin_min" in seg and s>=seg[kind+"_origin_min"] and d<=seg[kind+"_destination_max"]:
                assert split is None
                split = kind
        if split is None:
            continue
        history = steps[i-4:i+1]
        p = points[s]
        tvel, _ = derivatives(history, [points[k]["target"] for k in history], s, delta)
        av, ac = derivatives(history, [-points[k]["arithmetic"] for k in history], s, delta)
        mv, mc = derivatives(history, [-points[k]["gold_math_bpb"] for k in history], s, delta)
        rows.append(dict(run=seg["run"], size=seg["size"], split=split, origin=s, destination=d,
                         history=history, y=points[d]["target"], persist=p["target"],
                         trend=float(np.clip(p["target"]+tvel,EPS,1-EPS)),
                         features=[p["validation_ce"],math.log(6*seg["size"]*d*seg["batch_tokens"]),
                                   p["target"],tvel,-p["arithmetic"],-p["gold_math_bpb"],av,mv,ac,mc]))
    return rows

def predict(train, test, n):
    x=np.asarray([r["features"][:n] for r in train]); z=np.asarray([r["features"][:n] for r in test])
    mu=x.mean(axis=0); sd=x.std(axis=0); sd=np.where(sd>1e-12,sd,1)
    x=(x-mu)/sd; z=(z-mu)/sd
    y=np.clip([r["y"] for r in train],EPS,1-EPS); y=np.log(y/(1-y))
    a=np.column_stack((np.ones(len(x)),x)); b=np.column_stack((np.ones(len(z)),z))
    reg=np.diag([0]+[1]*n); beta=np.linalg.solve(a.T@a+reg,a.T@y)
    return 1/(1+np.exp(-np.clip(b@beta,-30,30))), dict(mean=mu.tolist(),scale=sd.tolist(),coef=beta.tolist())

def losses(y,p):
    p=np.clip(p,EPS,1-EPS)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    bins=[]
    for j in range(10):
        mask=(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))
        if mask.any(): bins.append(dict(bin=j,n=int(mask.sum()),pred=float(p[mask].mean()),obs=float(y[mask].mean())))
    return dict(n=len(y),log_loss=float(losses(y,p).mean()),brier=float(((y-p)**2).mean()),
                bias=float((p-y).mean()),bins=bins)

def bootstrap(test, a, b):
    y=np.asarray([r["y"] for r in test]); delta=losses(y,a)-losses(y,b)
    groups=[np.asarray([i for i,r in enumerate(test) if r["run"]==run]) for run in sorted({r["run"] for r in test})]
    rng=np.random.default_rng(20261201); draws=[]
    for _ in range(2000):
        selected=[]
        for g in groups:
            k=min(5,len(g)); starts=rng.integers(0,len(g)-k+1,size=math.ceil(len(g)/k))
            selected.extend(np.concatenate([g[s:s+k] for s in starts])[:len(g)])
        draws.append(float(delta[selected].mean()))
    return dict(mean=float(delta.mean()),interval=np.quantile(draws,[.025,.975]).tolist(),
                meaning="descriptive paired moving-block bootstrap within segment, not independent family inference")

def selftest():
    s=[0,1,3,7,8]; x=np.asarray(s)-8
    v,c=derivatives(s,2+3*x+4*x*x,8,1)
    assert abs(c-8)<1e-9
    assert abs(derivatives(s,2+3*x,8,1)[0]-3)<1e-9
    seg=dict(run="synthetic",size=7,batch_tokens=1,train_origin_min=4,train_destination_max=8,
             test_origin_min=9,test_destination_max=14)
    p={i:dict(target=.3+i*.01,arithmetic=1+i*.1,validation_ce=3-i*.01,gold_math_bpb=2+i*.1) for i in range(15)}
    rows=build_pairs(p,seg,2); assert rows and all(max(r["history"])==r["origin"]<r["destination"] for r in rows)
    before=next(r for r in rows if r["origin"]==4)
    p[6]["target"]=.99; p[6]["arithmetic"]=99
    after=next(r for r in build_pairs(p,seg,2) if r["origin"]==4)
    assert before["features"]==after["features"] and before["y"]!=after["y"]
    print("SELFTEST_OK irregular derivatives, origin leakage, exact horizon",flush=True)

def main(output):
    selftest()
    manifest=json.loads(MANIFEST.read_text()); cov=json.loads(COVERAGE.read_text())
    result=dict(status="coordinate_pending",manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                coverage_sha256=hashlib.sha256(COVERAGE.read_bytes()).hexdigest(),coordinate_audit=[],panels={})
    def save():
        pathlib.Path(output).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    save()
    panels={}
    for (project,run,_),seg in zip(RUNS,manifest["segments"]):
        assert run==seg["run"]
        entry=dict(run=run,project=project); result["coordinate_audit"].append(entry)
        try:
            expected=next(c for c in cov["records"] if c["run"]==run)
            data={name:fetch(project,run,METRICS[name],2000) for name in NAMES}
            for name, series in data.items():
                digest=hashlib.sha256(json.dumps(sorted(series)).encode()).hexdigest()
                assert digest==expected["metrics"][name]["2000"]["step_sha256"], f"coverage changed: {name}"
            steps=sorted(set.intersection(*(set(d) for d in data.values())))
            tokens=exact_tokens(project,run,steps)
            mismatch=[dict(step=s,logged=t,expected=s*seg["batch_tokens"]) for s,t in tokens.items() if t!=s*seg["batch_tokens"]]
            entry.update(n=len(steps),matched=len(tokens),missing=sorted(set(steps)-set(tokens)),
                         mismatch=mismatch,anchor_steps=sorted(tokens),batch_tokens=seg["batch_tokens"])
            if len(tokens)!=len(steps) or mismatch:
                entry["status"]="blocked_coordinate"; save()
                print("COORDINATE",json.dumps(entry),flush=True)
                continue
            points={s:{name:data[name][s] for name in NAMES} for s in steps}
            assert all(0<=p["target"]<=1 for p in points.values()), "invalid accuracy"
            panels[run]=points
            entry["status"]="verified_exact"
        except Exception as e:
            entry.update(status="error",error=repr(e)[:800])
        save()
        print("COORDINATE",json.dumps(entry),flush=True)
    if len(panels)!=len(RUNS):
        result["status"]="blocked_coordinate"; save()
        raise SystemExit("Coordinate gate failed; no regression fit, no score archive")
    result["panels"]=panels
    rows=[r for seg in manifest["segments"] for r in build_pairs(panels[seg["run"]],seg,manifest["horizon_tokens"])]
    train=[r for r in rows if r["split"]=="train"]; test=[r for r in rows if r["split"]=="test"]
    assert train and test and len({r["run"] for r in test})==3
    assert max(r["destination"] for r in train)<min(r["origin"] for r in test if r["run"]==train[0]["run"])
    y=np.asarray([r["y"] for r in test]); preds={}; fits={}
    for name,n in [("A_loss",1),("B_compute",2),("D_target_history",4),("E_static",6),("F_velocity",8),("G_curvature",10)]:
        preds[name],fits[name]=predict(train,test,n)
    # Original C contrast, deliberately supplementary to frozen nested history-controlled models.
    tr=[dict(r,features=[r["features"][i] for i in (0,1,4,5)]) for r in train]
    te=[dict(r,features=[r["features"][i] for i in (0,1,4,5)]) for r in test]
    preds["C_static_no_history"],fits["C_static_no_history"]=predict(tr,te,4)
    preds["persistence"]=np.asarray([r["persist"] for r in test]); preds["trend"]=np.asarray([r["trend"] for r in test])
    result.update(status="complete",train=train,test=test,fits=fits,predictions={k:v.tolist() for k,v in preds.items()},
                  overall={k:metrics(y,v) for k,v in preds.items()},
                  by_segment={run:{k:metrics(y[mask],v[mask]) for k,v in preds.items()}
                              for run in panels for mask in [np.asarray([r["run"]==run for r in test])]},
                  contrasts={a+" minus "+b:bootstrap(test,preds[a],preds[b]) for a,b in [
                      ("B_compute","C_static_no_history"),("D_target_history","E_static"),("E_static","F_velocity"),
                      ("F_velocity","G_curvature"),("persistence","F_velocity"),("trend","F_velocity")]})
    save()
    print("BACKTEST",json.dumps({k:result[k] for k in ("status","overall","by_segment","contrasts")}),flush=True)

if __name__=="__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        main(sys.argv[1])
