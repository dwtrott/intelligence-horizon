"""Frozen One-Shot RLVR partial-control pilot. Coordinates from artifact 15659753292,
sha256 561aadf2bf8642283d3875db7383b470c4e8b75b3c497453bbfccdb110269dbb.
No scores used in split selection. All zero-start records; no stitching.
Train destination <=240, origin >=80; test origin >=240, exact +40 logged steps.
Primary transfer 1.5B (base and distill) -> base7B; secondary leave-one-run-out
among 1.5B, plus base-only ->7B sensitivity. Equal-run fitting/scoring.
Logged-step conditional only: historical logger and wall-clock availability,
lineage and evaluation protocol still unverified. Step is not FLOPs, actor
loss is not validation CE; neither true loss nor compute is controlled.
Fractional Bernoulli loss on reported aggregate, not item-level uncertainty.
No emergence claim. Five-point one-sided quadratic, actual step units /20,
fixed ridge penalty .1 on standardized slopes, intercept penalty .01;
anchored on five-point target mean. Bootstrap runs (descriptive, related).
All models same coordinates; no hyperparameter or outcome-dependent selection.
"""
import json, hashlib, math, pathlib, urllib.request, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from olmo_sampled_coverage import QUERY
RUNS=[
("distill1.5B","7254740266.85185-f01f6950-395c-4993-b36b-39ee37ac6ca6",1480),
("distill1.5B","7255435594.47811-4923e9bc-49d4-45a4-b495-a8d9493e45a0",1040),
("distill1.5B","7255742309.20689-ca540383-78ed-4825-b2d7-1649d0b319de",1440),
("distill1.5B","7255765419.43600-451fc53b-8b24-4f61-ae2a-116016649f02",800),
("base1.5B","7255901031.47422-9a7fd9cd-c7c3-40e9-8972-6881cd2737ea",2120),
("base1.5B","7256248303.55896-abfab874-6217-42fa-8f7c-e507b2b74e80",1380),
("base1.5B","7256364000.23876-655136e9-e2a7-4628-83ed-afcb3006fae6",680),
("base1.5B","7257423144.31451-f339e860-50b4-466c-8c15-ddaf7f558fe2",1360),
("base7B","7254825097.67136-140b4cb0-771e-4000-9b1b-628fc3d136fc",1540),
("base7B","7255469947.35184-31975304-fb80-4469-851a-eb11c13a4732",660),
("base7B","7256293003.83325-004ab691-843d-45ee-9d69-01f083dc68b4",520),
("base7B","7256369865.63925-5481f98f-719c-403b-8a5d-7cc5ad12c21a",700),
("base7B","7257141580.72101-3c016a34-a8e3-49d6-ad72-f8ee522b888f",360)]
KEYS=["val/test_score/simplerl/aime24","val/test_score/simplerl/math500"]
def acquire(spec):
    g,r,last=spec
    def get(b):
        body=json.dumps(dict(query=QUERY,variables=dict(project="verl_few_shot",entity="yipingwanguw",name=r,specs=[json.dumps(dict(keys=["_step",k],samples=b)) for k in KEYS]))).encode()
        req=urllib.request.Request("https://api.wandb.ai/graphql",data=body,headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon/1.0"})
        with urllib.request.urlopen(req,timeout=45) as f: d=json.load(f)
        if d.get("errors"): raise ValueError(str(d["errors"])[:300])
        out=[]
        for k,rows in zip(KEYS,d["data"]["project"]["run"]["sampledHistory"],strict=True):
            if isinstance(rows,str): rows=json.loads(rows)
            if len(rows)>=b: raise ValueError("truncated history")
            a={}
            for x in rows:
                s,v=x.get("_step"),x.get(k)
                if type(s) not in (int,float) or not math.isfinite(s) or int(s)!=s or type(v) not in (int,float) or not math.isfinite(v): continue
                if not 0<=v<=1: raise ValueError("nonprobability")
                s=int(s)
                if s in a and a[s]!=v: raise ValueError("conflict")
                a[s]=v
            out.append(a)
        return out
    a,b=get(2000),get(4000)
    if a!=b: raise ValueError("unstable scores "+r)
    steps=list(range(0,last+1,20))
    if sorted(set(a[0])&set(a[1]))!=steps: raise ValueError("support drift "+r)
    return dict(group=g,run=r,steps=steps,target=[a[0][s] for s in steps],precursor=[a[1][s] for s in steps])
def derivative(s,p):
    x=(np.asarray(s)-s[-1])/20
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x,x*x/2]),p,rcond=None)[0]
    return coef[1:].tolist()
def features(panel):
    rows=[]
    for d in panel:
        s=d["steps"]; p=d["target"]; q=d["precursor"]
        for j in range(4,len(s)-2):
            assert s[j+2]==s[j]+40
            h=s[j-4:j+1]; a=p[j-4:j+1]; b=q[j-4:j+1]
            rows.append(dict(run=d["run"],group=d["group"],origin=s[j],destination=s[j+2],y=p[j+2],anchor=float(np.mean(a)),persist=a[-1],
            x=[math.log1p(s[j]/20),a[-1],float(np.mean(a)),*derivative(h,a),b[-1],float(np.mean(b)),*derivative(h,b)]))
    return rows
def weights(rows):
    ids=[r["run"] for r in rows]
    w=np.array([1/ids.count(i) for i in ids]);return w/w.sum()
def fit(train,test,n):
    x=np.array([r["x"][:n] for r in train]); z=np.array([r["x"][:n] for r in test])
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-12]=1
    x=np.column_stack([np.ones(len(x)),(x-mu)/sd]);z=np.column_stack([np.ones(len(z)),(z-mu)/sd])
    y=np.array([r["y"] for r in train]);w=weights(train)
    o=logit(np.clip([r["anchor"] for r in train],1e-5,1-1e-5))
    ot=logit(np.clip([r["anchor"] for r in test],1e-5,1-1e-5))
    pen=np.r_[.01,np.repeat(.1,n)]
    def obj(b):
        a=o+x@b
        return np.dot(w,np.logaddexp(0,a)-y*a)+.5*np.dot(pen,b*b)
    def jac(b):
        return x.T@(w*(expit(o+x@b)-y))+pen*b
    def hess(b):
        p=expit(o+x@b);return x.T@((w*p*(1-p))[:,None]*x)+np.diag(pen)
    a=minimize(obj,np.zeros(n+1),jac=jac,method="BFGS",options={"gtol":1e-10})
    b=minimize(obj,np.zeros(n+1),jac=jac,hess=hess,method="trust-exact",options={"gtol":1e-10})
    pa=expit(ot+z@a.x);pb=expit(ot+z@b.x)
    gap=float(np.max(np.abs(pa-pb)))
    if gap>1e-6 or max(np.linalg.norm(jac(a.x)),np.linalg.norm(jac(b.x)))>1e-7: raise ValueError("optimizer mismatch")
    return pa.tolist(),gap
def predict(train,test):
    preds={k:[r[k] for r in test] for k in ["anchor","persist"]};gaps={}
    for k,n in [("history_step",5),("static",7),("velocity",8),("acceleration",9)]:
        preds[k],gaps[k]=fit(train,test,n)
    return [dict(r,predictions={k:v[i] for k,v in preds.items()}) for i,r in enumerate(test)],gaps
def summarize(rows):
    y=np.array([r["y"] for r in rows]);w=weights(rows)
    ids=sorted({r["run"] for r in rows}); rr=np.array([r["run"] for r in rows])
    metrics={}; loss={}
    for k in rows[0]["predictions"]:
        p=np.clip([r["predictions"][k] for r in rows],1e-5,1-1e-5)
        ll=-y*np.log(p)-(1-y)*np.log1p(-p);loss[k]=ll
        # signed global calibration and equal-run absolute mean bias
        metrics[k]=dict(logloss=float(w@ll),brier=float(w@(p*p-2*p*y+y)),calibration_bias=float(w@(p-y)),run_abs_bias=float(np.mean([abs(np.mean((p-y)[rr==i])) for i in ids])))
    rng=np.random.default_rng(2718); sample=rng.integers(0,len(ids),size=(10000,len(ids)))
    diffs={}
    for a,b in [("history_step","static"),("static","velocity"),("velocity","acceleration"),("anchor","acceleration"),("persist","acceleration")]:
        d=np.array([np.mean((loss[a]-loss[b])[rr==i]) for i in ids])
        diffs[a+"-"+b]=dict(mean=float(d.mean()),interval=np.quantile(d[sample].mean(1),[.025,.975]).tolist(),per_run=dict(zip(ids,d.tolist())))
    return dict(n=len(rows),runs=len(ids),metrics=metrics,improvements=diffs)
def main():
    if sys.argv[1]=="acquire":
        with ThreadPoolExecutor(max_workers=4) as pool: panel=list(pool.map(acquire,RUNS))
        pathlib.Path(sys.argv[2]).write_text(json.dumps(panel,sort_keys=True)+"\n")
        return
    panel=json.loads(pathlib.Path(sys.argv[2]).read_text())
    assert [(d["group"],d["run"],d["steps"][-1]) for d in panel]==RUNS
    for d in panel:
        assert d["steps"]==list(range(0,d["steps"][-1]+1,20))
        assert all(len(d[k])==len(d["steps"]) and all(0<=v<=1 for v in d[k]) for k in ["target","precursor"])
    rows=features(panel); early=[r for r in rows if r["destination"]<=240 and r["group"]!="base7B"]
    late=[r for r in rows if r["origin"]>=240]
    test=[r for r in late if r["group"]=="base7B"]
    assert len(early)==56 and len(test)==124
    results={}
    for name,train in [("small_to_7B",early),("base_only_to_7B",[r for r in early if r["group"]=="base1.5B"])]:
        p,g=predict(train,test);results[name]=dict(summary=summarize(p),predictions=p,optimizer_gaps=g)
    pp=[];gg={}
    for rid in sorted({r["run"] for r in early}):
        tr=[r for r in early if r["run"]!=rid];te=[r for r in late if r["run"]==rid]
        p,g=predict(tr,te);pp+=p;gg[rid]=g
    results["small_leave_run_out"]=dict(summary=summarize(pp),predictions=pp,optimizer_gaps=gg)
    for group in ["base1.5B","distill1.5B"]:
        results["small_leave_run_out"][group]=summarize([r for r in pp if r["group"]==group])
    out=dict(scope="logged-coordinate retrospective partial-control proxy; not verified live availability or independent model family",source_sha256=hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest(),results=results)
    pathlib.Path(sys.argv[3]).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:v["summary"] for k,v in results.items()},sort_keys=True))
if __name__=="__main__": main()
