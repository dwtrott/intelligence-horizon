"""Frozen three-point MATH checkpoint pilot. CPU only; see protocol."""
import hashlib,json,subprocess,io,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[1]
TREE="b9338536dbbc989398cf05fed5c8beb6c3fcb4e8"
RUNS={
 "math_orig_6epochs_full_lr0.0002_bs24":[312,625,937,1250,1562,1872],
 "math_orig_6epochs_full_lr5e-05_bs24":[312,625,937,1250,1562,1872],
 "math_orig_6epochs_full_lr5e-07_bs24":[312,625,937,1250,1562,1872],
 "math_orig_6epochs_half_lr2e-05_bs24":[156,312,468,624,780,936],
 "math_orig_12epochs_quarter_lr2e-05_bs24":[156,312,468,624,780,936],
}
TRAIN=list(RUNS)[:3]; TEST=list(RUNS)[3:]
SPECS={"test_answer_types5_seed2.npy":("<i8",(5000,5)),
       "train_answer_types5_seed2.npy":("<i8",(7500,5)),
       "train_num_tokens.npy":("<i8",(7500,)),
       "train_perplexities.npy":("<f8",(7500,))}
def counts(x):
    assert np.isin(x,[0,1,2]).all()
    c=np.bincount(x.ravel(),minlength=3)
    return dict(counts=c.tolist(),correct=float(c[0]/c.sum()),recognized=float((c[0]+c[1])/c.sum()),
                conditional=float(c[0]/(c[0]+c[1])) if c[0]+c[1] else None)
def acquire(source):
    manifest=json.loads((ROOT/"results/premem_archive_manifest.json").read_text())
    assert manifest["tree"]==TREE
    lookup={r["path"]:r for r in manifest["files"]}
    def git(*args): return subprocess.check_output(["git","-C",source,*args])
    tree={}
    for line in git("ls-tree","-r","-z",TREE).split(b"\0"):
        if line:
            meta,path=line.split(b"\t",1)
            tree[path.decode()]=meta.split()[2].decode()
    panel=[]
    for run,steps in RUNS.items():
        for step in steps:
            a={};hashes={}
            for filename,(dtype,shape) in SPECS.items():
                path=f"ckpts/{run}/checkpoint-{step}/{filename}"
                m=lookup[path]
                assert tree[path]==m["sha"]
                raw=git("cat-file","blob",m["sha"])
                assert len(raw)==m["size"]
                h=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
                assert h==m["sha"]
                x=np.load(io.BytesIO(raw),allow_pickle=False)
                assert x.dtype.str==dtype and x.shape==shape and x.flags.c_contiguous
                a[filename]=x; hashes[filename]=h
            t,p=a["train_num_tokens.npy"],a["train_perplexities.npy"]
            assert (t>0).all() and np.isfinite(p).all() and (p>0).all()
            panel.append(dict(run=run,step=step,hashes=hashes,train=counts(a["train_answer_types5_seed2.npy"]),
                test=counts(a["test_answer_types5_seed2.npy"]),train_token_weighted_nll=float(np.average(np.log(p),weights=t)),
                train_solution_tokens=int(t.sum())))
    gate=json.loads((ROOT/"results/premem_three_point_train_gate.json").read_text())
    for r,s in zip(gate,panel):
        assert all(r[k]==s[k] for k in ["run","step","hashes","train","test","train_solution_tokens"])
        assert abs(r["train_token_weighted_nll"]-s["train_token_weighted_nll"])<1e-12
    return panel
def features(hist):
    assert len(hist)==3
    steps=np.array([r["step"] for r in hist]); assert np.all(np.diff(steps)>0)
    x=(steps-steps[-1])/312.
    X=np.column_stack((np.ones(3),x,x*x/2))
    y=np.array([r["test"]["correct"] for r in hist]); z=np.array([r["train"]["correct"] for r in hist])
    dy=np.linalg.solve(X,y);dz=np.linalg.solve(X,z)
    assert np.max(abs(X@dy-y))<1e-12 and np.max(abs(X@dz-z))<1e-12
    return np.array([hist[-1]["train_token_weighted_nll"],np.log(steps[-1]),y[-1],y.mean(),dy[1],dy[2],z[-1],dz[1],dz[2]])
def build(panel):
    rows=[]
    for run,steps in RUNS.items():
        p=sorted([r for r in panel if r["run"]==run],key=lambda r:r["step"])
        assert [r["step"] for r in p]==steps
        for i in (2,3,4):
            hist=p[i-2:i+1]; x=features(hist)
            # Check prefix truncation leaves exact same origin information.
            pref=[r for r in p if r["step"]<=p[i]["step"]]
            assert np.array_equal(x,features(pref[-3:]))
            rows.append(dict(run=run,origin=steps[i],destination=steps[i+1],history_steps=steps[i-2:i+1],
                x=x.tolist(),y=p[i+1]["test"]["correct"],target=p[i]["test"]["correct"]))
    return rows
def ll(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return -y*np.log(p)-(1-y)*np.log1p(-p)
def fit(train,test,k):
    X=np.array([r["x"][:k] for r in train]);Y=np.array([r["y"] for r in train])
    mu=X.mean(0); sd=X.std(0);sd[sd==0]=1
    A=np.column_stack((np.ones(len(X)),(X-mu)/sd))
    off=logit(np.clip([r["target"] for r in train],1e-6,1-1e-6))
    def fun(b):
        eta=off+A@b
        return float(np.mean(np.logaddexp(0,eta)-Y*eta)+0.5*(b[1:]@b[1:]))
    def jac(b): return A.T@(expit(off+A@b)-Y)/len(Y)+np.r_[0,b[1:]]
    def hess(b):
        p=expit(off+A@b);return (A.T*(p*(1-p)))@A/len(Y)+np.diag(np.r_[0,np.ones(k)])
    b=minimize(fun,np.zeros(k+1),jac=jac,hess=hess,method="trust-exact",options={"gtol":1e-10}).x
    b2=minimize(fun,np.zeros(k+1),jac=jac,method="BFGS",options={"gtol":1e-10}).x
    assert np.max(np.abs(jac(b)))<1e-7 and np.max(np.abs(jac(b2)))<1e-7
    B=np.column_stack((np.ones(len(test)),(np.array([r["x"][:k] for r in test])-mu)/sd))
    testoff=logit(np.clip([r["target"] for r in test],1e-6,1-1e-6))
    p=expit(testoff+B@b);d=float(np.max(abs(p-expit(testoff+B@b2))));assert d<1e-6
    return p,dict(mu=mu.tolist(),sd=sd.tolist(),coefficients=b.tolist(),gradient_max=float(np.max(abs(jac(b)))),independent_prediction_discrepancy=d)
def analyze(panel):
    rows=build(panel);train=[r for r in rows if r["run"] in TRAIN];test=[r for r in rows if r["run"] in TEST]
    assert len(train)==9 and len(test)==6
    y=np.array([r["y"] for r in test]);p={"persistence":np.array([r["target"] for r in test]),
        "mean3":np.array([r["x"][3] for r in test])};fits={}
    for name,k in [("history_loss_step",6),("static",7),("velocity",8),("acceleration",9)]:
        p[name],fits[name]=fit(train,test,k)
    scores={};runloss={}
    for name,v in p.items():
        e=v-y;l=ll(y,v);runloss[name]={}
        for run in TEST:
            inds=np.array([r["run"]==run for r in test]);runloss[name][run]=float(l[inds].mean())
        bins=[]
        for i in range(5):
            ix=(v>=i/5)&((v<(i+1)/5) if i<4 else (v<=1))
            bins.append(dict(n=int(ix.sum()),pred=float(v[ix].mean()) if ix.any() else None,obs=float(y[ix].mean()) if ix.any() else None))
        scores[name]=dict(log_loss=float(np.mean(list(runloss[name].values()))),mse=float(np.mean(e**2)),bias=float(e.mean()),
            ece5=float(sum(b["n"]*abs(b["pred"]-b["obs"]) for b in bins if b["n"])/len(y)),bins=bins,per_run_log_loss=runloss[name])
    contrasts={}
    for a,b in [("history_loss_step","static"),("static","velocity"),("velocity","acceleration"),("persistence","acceleration"),("mean3","acceleration")]:
        d=[runloss[a][r]-runloss[b][r] for r in TEST];draws=[(x+z)/2 for x in d for z in d]
        contrasts[a+" minus "+b]=dict(mean=float(np.mean(d)),per_run=dict(zip(TEST,d)),all_four_bootstrap_draws=draws,range=[min(draws),max(draws)])
    for i,r in enumerate(test): r["predictions"]={k:float(v[i]) for k,v in p.items()}
    return dict(tree=TREE,train_runs=TRAIN,test_runs=TEST,panel=panel,train=train,test=test,fits=fits,scores=scores,contrasts=contrasts)
if __name__=="__main__":
    result=analyze(acquire(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"scores":result["scores"],"contrasts":result["contrasts"]},sort_keys=True))
