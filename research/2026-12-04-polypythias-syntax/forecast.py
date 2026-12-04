"""Frozen score-blind PolyPythias syntax forecast, public CPU only."""
import collections, hashlib, importlib.util, json, re, subprocess, sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("geometry",P.parent/"2026-12-03-polypythias"/"geometry_forecast.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
REV="0ed1e408923479f8bb89333a21f8638a3077a7ea"
TASKS=["blimp_complex_NP_island","blimp_anaphor_gender_agreement","blimp_anaphor_number_agreement","blimp_determiner_noun_agreement_1"]
CFG=["a6f224667d9a9fdeb30826c99f9148f8517cf4476e98811bdb1e1ab4d3c3b522","8f29f433ffcee66e14e3d8bf133585f1c91d7bda5ec882c85695603108e0d521","d43602857b13eda52237bb5c126acd7257be86891bda29c39b56257aef7c3209","09cfb00d5f7f1f0d454e56857cd153a8bb247f6ed0c848b22175cb296fc6841a"]
SIZES=[14,31,70]; SEEDS=list(range(1,10)); STEPS=[512,11000,12000,13000,14000,15000,60000,70000,80000,90000,100000,110000,120000,130000,143000]
def acquire(root):
    def git(*a):return subprocess.check_output(["git","-C",str(root),*a])
    assert git("rev-parse","HEAD").decode().strip()==REV
    found=collections.defaultdict(list)
    for line in git("ls-tree","-rz","HEAD").split(b"\0"):
        if not line:continue
        meta,path=line.decode().split("\t",1);m=re.fullmatch(r"pythia-(14|31|70)m-seed([1-9])/step([0-9]+)/.+/results_[^/]+\.json",path)
        if not m:continue
        size,seed,step=map(int,m.groups())
        if step not in STEPS:continue
        raw=(root/path).read_bytes();sha=meta.split()[2];assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha
        obj=json.loads(raw);conf=obj.get("config",{});fields=dict(re.findall(r"(?:^|,)([^=,]+)=([^,]+)",conf.get("model_args") or ""));expected=f"EleutherAI/pythia-{size}m-seed{seed}"
        if fields.get("pretrained")!=expected or fields.get("revision")!=f"step{step}" or obj.get("model_name")!=expected or conf.get("limit") is not None:continue
        if not all(t in obj["results"] for t in TASKS):continue
        if not all(hashlib.sha256(json.dumps(obj["configs"][t],sort_keys=True,separators=(",",":")).encode()).hexdigest()==c and obj["n-shot"][t]==0 and obj["n-samples"][t]["effective"]==obj["n-samples"][t]["original"]==1000 for t,c in zip(TASKS,CFG)):continue
        counts=[]
        for t in TASKS:
            val=float(obj["results"][t]["acc,none"]);assert 0<=val<=1 and abs(val*1000-round(val*1000))<1e-6
            counts.append(round(val*1000))
        found[size,seed,step].append(dict(size=size,seed=seed,step=step,counts=counts,path=path,blob=sha))
    panel=[]
    for size in SIZES:
        for seed in SEEDS:
            for step in STEPS:
                v=found[size,seed,step];assert len(v)==1,(size,seed,step,len(v));panel.append(v[0])
    return panel
def memory(x,h,tau):
    w=np.exp(x/tau);return np.trapezoid(h*w[:,None],x,axis=0)/np.trapezoid(w,x)
def features(panel):
    a={(r["size"],r["seed"],r["step"]):np.array(r["counts"])/1000 for r in panel};rows=[]
    for size in SIZES:
        for seed in SEEDS:
            for i in range(4,len(STEPS)-1):
                step=STEPS[i];horizon=STEPS[i+1]-step;hist_steps=STEPS[i-4:i+1];x=(np.array(hist_steps)-step)/10000;h=np.array([a[size,seed,s] for s in hist_steps])
                assert x[-1]==0 and np.all(np.diff(x)>0) and horizon>0
                b=np.linalg.lstsq(np.column_stack([np.ones(5),x,x*x/2]),h,rcond=None)[0]
                mem=np.array([memory(x,h,t) for t in [1.,4.]])
                c=[np.log(step),np.log(size),np.log(horizon),h[-1,0],h[:,0].mean(),b[1,0],b[2,0],*mem[:,0]]
                rows.append(dict(size=size,seed=seed,step=step,destination=STEPS[i+1],horizon=horizon,hist=h[:,0].tolist(),y=float(a[size,seed,STEPS[i+1]][0]),control=list(map(float,c)),pre=h[-1,1:].tolist(),mem=mem[:,1:].T.ravel().tolist()))
    return rows
def std(x,t):
    s=x[t].std(0);return (x-x[t].mean(0))/np.where(s>1e-12,s,1)
def designs(rows,t):
    x=std(np.array([r["control"] for r in rows]),t);p=std(np.array([r["pre"] for r in rows]),t);m=std(np.array([r["mem"] for r in rows]),t)
    base=np.column_stack([x]+[x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1])])
    add=np.column_stack([base,p,p*p]);mem=np.column_stack([add,m,m*m])
    v=np.column_stack([p[:,0],m[:,:2],p[:,1],m[:,2:4],p[:,2],m[:,4:6]])
    inter=np.column_stack([mem]+[v[:,i]*v[:,j] for i in range(9) for j in range(i+1,9) if i//3!=j//3])
    return dict(null=base,static=add,memory=mem,interactions=inter)
def evaluate(rows,scale=False,event=False):
    size=np.array([r["size"] for r in rows]);seed=np.array([r["seed"] for r in rows]);y=np.array([r["y"] for r in rows]);cur=np.array([r["hist"][-1] for r in rows]);hist=np.array([r["hist"] for r in rows]);out=[];folds=[]
    splits=[(size!=70,size==70)] if scale else [(~np.isin(seed,s),np.isin(seed,s)) for s in [[1,4,7],[2,5,8],[3,6,9]]]
    for tr,te in splits:
        if event:tr=tr&(cur<.75);te=te&(cur<.75)
        t=np.flatnonzero(tr);e=np.flatnonzero(te);yy=(y>=.75).astype(float) if event else y
        folds.append(dict(fit=len(t),test=len(e),fit_mean=float(yy[t].mean()) if len(t) else None,test_mean=float(yy[e].mean()) if len(e) else None))
        if not len(e) or not len(t) or not 0<yy[t].mean()<1:continue
        if event:pred=dict(prevalence=np.full(len(e),yy[t].mean()),historical=(1+(hist[e]>=.75).sum(1))/7,persistence=np.full(len(e),.01))
        else:pred=dict(historical=hist[e].mean(1),persistence=cur[e])
        for k,X in designs(rows,t).items():pred[k],err=g.fit_predict(X[t],yy[t],X[e]);assert err<1e-6
        for j,i in enumerate(e):out.append(dict(size=int(size[i]),seed=int(seed[i]),step=rows[i]["step"],horizon=rows[i]["horizon"],y=float(yy[i]),pred={k:float(v[j]) for k,v in pred.items()}))
    return out,folds
def summary(rows):
    if not rows:return None
    y=np.array([r["y"] for r in rows]);seed=np.array([r["seed"] for r in rows]);keys=rows[0]["pred"];p={k:np.array([r["pred"][k] for r in rows]) for k in keys};ll={k:g.losses(y,v) for k,v in p.items()}
    rng=np.random.default_rng(20261204);u=np.unique(seed);n=np.array([sum(seed==s) for s in u]);ix=rng.integers(len(u),size=(20000,len(u)));contrasts={}
    for a,b in [("null","static"),("static","memory"),("memory","interactions"),("null","interactions"),("historical","interactions")]:
        d=ll[a]-ll[b];s=np.array([d[seed==v].sum() for v in u]);bs=s[ix].sum(1)/n[ix].sum(1)
        contrasts[a+"-"+b]=[float(d.mean()),*np.quantile(bs,[.025,.975]).tolist()]
    return dict(n=len(rows),seeds=len(u),mean=float(y.mean()),metrics={k:g.metrics(y,v) for k,v in p.items()},contrasts=contrasts)
def main(root,out):
    out.mkdir(parents=True,exist_ok=True);panel=acquire(root);rows=features(panel);assert len(panel)==405 and len(rows)==270
    results={};preds={}
    for scale in [False,True]:
        for event in [False,True]:
            k=("scale" if scale else "seeds")+("_transition" if event else "_accuracy")
            rs,folds=evaluate(rows,scale,event);preds[k]=rs
            results[k]=dict(folds=folds,overall=summary(rs),by_size={str(s):summary([r for r in rs if r["size"]==s]) for s in SIZES},by_horizon={label:summary([r for r in rs if (r["horizon"]<=10000)==short]) for label,short in [("short",True),("long",False)]})
    g.dump(out/"panel.json",panel);g.dump(out/"predictions.json",preds);g.dump(out/"summary.json",results)
    print(json.dumps({k:v["overall"] for k,v in results.items()},sort_keys=True))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
