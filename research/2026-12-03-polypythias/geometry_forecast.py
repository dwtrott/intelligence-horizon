"""Execute frozen geometry protocol; run from a pinned upstream git checkout."""
import collections, hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
REV="0ed1e408923479f8bb89333a21f8638a3077a7ea"
TASKS=["hendrycks_math_geometry","hendrycks_math_algebra","hendrycks_math_prealgebra","arc_challenge"]
METRICS=["exact_match,none"]*3+["acc_norm,none"]
NS=[479,1187,871,1172]
CFG=["2d2023b0251d06d6282a32fd4037a718e6ab10384a10d2759025c5d857ddcaa9","ef43b4f298c89fde58b56857a01ac7cdd86ea5625bd143c42d64bebec66e70ba","3737b798181f55f06e85dc3d077617cdb1ed44074498aa2691a2737d184c5d3d","42e68fa1fb9f3718287da66fbe69a6c7e50b44326d0128a326e8fc8bf10b3388"]
SEEDS=[1,3,4,6,7,8,9]; ORIGINS=range(5000,48001,1000)
def dump(p,obj): p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
def acquire(root):
    def git(*a): return subprocess.check_output(["git","-C",str(root),*a])
    assert git("rev-parse","HEAD").decode().strip()==REV
    found=collections.defaultdict(list)
    for line in git("ls-tree","-rz","HEAD").split(b"\0"):
        if not line: continue
        meta,path=line.decode().split("\t",1)
        m=re.fullmatch(r"pythia-14m-seed([0-9])/step([0-9]+)/.+/results_[^/]+\.json",path)
        if not m: continue
        seed,step=map(int,m.groups())
        if seed not in SEEDS or step not in range(1000,52001,1000):continue
        raw=(root/path).read_bytes();sha=meta.split()[2]
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha
        obj=json.loads(raw);conf=obj.get("config",{})
        fields=dict(re.findall(r"(?:^|,)([^=,]+)=([^,]+)",conf.get("model_args") or ""))
        expected=f"EleutherAI/pythia-14m-seed{seed}"
        if fields.get("pretrained")!=expected or fields.get("revision")!=f"step{step}" or obj.get("model_name")!=expected or conf.get("limit") is not None:continue
        for j,t in enumerate(TASKS):
            if t not in obj["results"]:continue
            cfg=obj["configs"][t]
            assert hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()==CFG[j]
            assert obj["n-shot"][t]==0 and obj["n-samples"][t]["effective"]==obj["n-samples"][t]["original"]==NS[j]
            val=float(obj["results"][t][METRICS[j]])
            assert np.isfinite(val) and 0<=val<=1 and abs(val*NS[j]-round(val*NS[j]))<1e-6,(path,t,val)
            found[seed,step,j].append({"value":val,"path":path,"blob":sha})
    panel=[]
    for seed in SEEDS:
        for step in range(1000,52001,1000):
            vals=[]
            for j in range(4):
                v=found[seed,step,j];assert len(v)==1,(seed,step,j,len(v))
                vals.append(v[0])
            panel.append({"seed":seed,"step":step,"tasks":dict(zip(TASKS,vals))})
    return panel
def features(panel):
    a={(r["seed"],r["step"]):np.array([r["tasks"][t]["value"] for t in TASKS]) for r in panel}
    # LS on regular history coordinates, quadratic coefficient = half acceleration.
    t=np.arange(-4,1,dtype=float); D=np.column_stack([np.ones(5),t,t*t/2])
    out=[]
    for seed in SEEDS:
        for step in ORIGINS:
            hist=np.array([a[seed,step-1000*i] for i in range(4,-1,-1)])
            fit=np.linalg.lstsq(D,hist,rcond=None)[0]
            l=np.log(step/1000)
            control=[l,step/1000,l*l,l*l*l,hist[-1,0],hist[:,0].mean(),fit[1,0],fit[2,0]]
            prec=np.stack([hist[-1,1:],fit[1,1:],fit[2,1:]],axis=1)
            inter=[float(x*y) for i in range(3) for j in range(i+1,3) for x in prec[i] for y in prec[j]]
            out.append(dict(seed=seed,step=step,y=float(a[seed,step+4000][0]),hist=hist[:,0].tolist(),control=control,additive=control+prec.ravel().tolist(),interaction=control+prec.ravel().tolist()+inter))
    return out
def fit_predict(X,y,Xtest):
    X=np.asarray(X,float);Xtest=np.asarray(Xtest,float);y=np.asarray(y,float)
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-12]=1
    A=np.column_stack([np.ones(len(X)),(X-mu)/sd]);T=np.column_stack([np.ones(len(Xtest)),(Xtest-mu)/sd])
    reg=np.r_[0,np.full(A.shape[1]-1,.1)]
    assert 0<y.mean()<1,"no finite intercept"
    def fg(w):
        z=A@w;p=expit(z)
        return np.mean(np.logaddexp(0,z)-y*z)+.5*np.sum(reg*w*w),A.T@(p-y)/len(y)+reg*w
    w=np.r_[logit(y.mean()),np.zeros(A.shape[1]-1)]
    for _ in range(100):
        f,g=fg(w)
        if np.max(np.abs(g))<1e-11:break
        p=expit(A@w);H=A.T@((p*(1-p))[:,None]*A)/len(y)+np.diag(reg)
        delta=np.linalg.solve(H,g);alpha=1.
        while fg(w-alpha*delta)[0]>f+1e-15:
            alpha*=.5
            if alpha<1e-8:raise RuntimeError("Newton line search")
        w-=alpha*delta
    assert np.max(np.abs(fg(w)[1]))<1e-8
    independent=minimize(fg,np.r_[logit(y.mean()),np.zeros(A.shape[1]-1)],jac=True,method="BFGS",options={"gtol":1e-10,"maxiter":2000})
    discrepancy=float(np.max(np.abs(expit(T@independent.x)-expit(T@w)))) if len(T) else 0.
    assert discrepancy<1e-6 and np.max(np.abs(fg(independent.x)[1]))<1e-7,discrepancy
    return expit(T@w),discrepancy
def losses(y,p):
    p=np.clip(p,1e-6,1-1e-6);return -y*np.log(p)-(1-y)*np.log1p(-p)
def metrics(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return {"log_loss":float(losses(y,p).mean()),"brier":float(np.mean(y*(1-p)**2+(1-y)*p*p)),"calibration_bias":float(np.mean(p-y)),"observed":float(y.mean()),"predicted":float(p.mean())}
def contrast(y,p,q,seed,step):
    d=losses(y,p)-losses(y,q);rng=np.random.default_rng(20261203)
    means=[];by={}
    for s in [8,9]:
        a=d[seed==s];by[str(s)]=float(a.mean()) if len(a) else None
        # Circular blocks require consecutive original coordinates; skip for gaps.
        if not len(a) or np.any(np.diff(step[seed==s])!=1000):return {"mean":float(d.mean()),"by_seed":{str(k):float(d[seed==k].mean()) if np.any(seed==k) else None for k in [8,9]},"conditional_interval":None}
        starts=rng.integers(0,len(a),size=(20000,(len(a)+7)//8))
        ix=((starts[:,:,None]+np.arange(8))%len(a)).reshape(20000,-1)[:,:len(a)]
        means.append(a[ix].sum(axis=1))
    return {"mean":float(d.mean()),"by_seed":by,"conditional_interval":np.quantile(sum(means)/len(d),[.025,.975]).tolist()}
def evaluate(rows,event=False,threshold=None):
    tr=[r for r in rows if r["seed"]<8];te=[r for r in rows if r["seed"]>=8]
    if event:
        tr=[r for r in tr if r["hist"][-1]<threshold];te=[r for r in te if r["hist"][-1]<threshold]
    y=np.array([r["y"] for r in te]);ytr=np.array([r["y"] for r in tr])
    if event:y=(y>=threshold).astype(float);ytr=(ytr>=threshold).astype(float)
    seed=np.array([r["seed"] for r in te]);step=np.array([r["step"] for r in te])
    summary={"fit_n":len(tr),"test_n":len(te),"fit_mean":float(ytr.mean()) if len(ytr) else None,"test_mean":float(y.mean()) if len(y) else None}
    if not len(y) or not len(ytr) or not 0<ytr.mean()<1:return summary,[]
    if event:
        p={"prevalence":np.full(len(te),ytr.mean()),"historical":np.array([(1+sum(v>=threshold for v in r["hist"]))/7 for r in te]),"persistence":np.full(len(te),.01)}
    else:p={"historical":np.array([np.mean(r["hist"]) for r in te]),"persistence":np.array([r["hist"][-1] for r in te])}
    diffs={}
    for k in ["control","additive","interaction"]:
        p[k],diffs[k]=fit_predict([r[k] for r in tr],ytr,[r[k] for r in te])
    summary["metrics"]={k:metrics(y,v) for k,v in p.items()}
    summary["by_seed"]={str(s):{k:metrics(y[seed==s],v[seed==s]) for k,v in p.items()} for s in [8,9] if np.any(seed==s)}
    summary["contrasts"]={k+"_to_interaction":contrast(y,p[k],p["interaction"],seed,step) for k in ["historical","persistence","control","additive"]};summary["optimizer_discrepancy"]=diffs
    pred=[{"seed":int(s),"step":int(t),"y":float(v),"predictions":{k:float(a[i]) for k,a in p.items()}} for i,(s,t,v) in enumerate(zip(seed,step,y))]
    return summary,pred
def main(root,out):
    out.mkdir(parents=True,exist_ok=True);panel=acquire(root);rows=features(panel)
    assert len(rows)==308
    s,p=evaluate(rows)
    threshold=max(1,int(np.ceil(np.quantile([r["y"] for r in rows if r["seed"]<8],.75)*479-1e-10)))/479
    e,ep=evaluate(rows,True,threshold)
    result={"accuracy":s,"transition":{"threshold":threshold,**e},"revision":REV}
    dump(out/"panel.json",panel);dump(out/"predictions.json",{"accuracy":p,"transition":ep});dump(out/"summary.json",result)
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
