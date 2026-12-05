"""Implement frozen protocol 34cae4c. CPU only, no model inference.
Run metadata gate first, then this script with metadata.json and output.json.
"""
import ast, collections, csv, hashlib, io, json, math, pathlib, sys, tempfile, urllib.request
from decimal import Decimal
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import pyarrow.parquet as pq
from datadecide_math_metadata import TASKS, COLS, SHAS, BASE, REV

ROOT=pathlib.Path(".")
GATE=json.loads((ROOT/"results/datadecide_exact_checkpoint_gate.json").read_text())
SUP=json.loads((ROOT/"results/datadecide_mathematical_horizon_support.json").read_text())
GROUP={tuple(json.loads(d["key"])):d["group"] for d in GATE["details"]}
SIZES={"300M","530M","750M"}
MODELS=["loss","loss_compute","controls","static","velocity","acceleration"]
BASELINES=["persistence","mean","trend"]
CONTRASTS=[("controls","static"),("static","velocity"),("velocity","acceleration"),("persistence","acceleration"),("controls","acceleration"),("trend","acceleration")]

def download(url):
    with urllib.request.urlopen(url,timeout=120) as r: return r.read()

def select(meta):
    assert meta["revision"]==REV and meta["hashes"]==SHAS
    assert meta["counts"]["complete_checkpoint_keys"]==4636
    train,test=[],[]
    for d in meta["details"]:
        k=tuple(d["key"])
        if k[1] not in SIZES: continue
        held=k[0].startswith(("Falcon","FineWeb"))
        for p in d["pairs"]:
            out=train if not held and p["role"]=="early" else test if held and p["role"]=="late" else None
            if out is None: continue
            h=p["history"]
            assert len(h)==5 and sorted(set(h))==h and h[-1]==p["origin"]<p["destination"]
            out.append({"run":list(k),**p})
    assert (len(train),len({tuple(r["run"]) for r in train}),len(test),len({tuple(r["run"]) for r in test}))==(352,29,117,9)
    return train,test

def collect(pairs):
    needed={(tuple(r["run"]),s) for r in pairs for s in r["history"]+[r["destination"]]}
    rows={}
    with tempfile.TemporaryDirectory() as tmp:
        for i,expected in enumerate(SHAS):
            name=f"train-{i:05d}-of-00004.parquet"
            path=pathlib.Path(tmp)/name
            h=hashlib.sha256()
            with urllib.request.urlopen(BASE+name,timeout=120) as r,path.open("wb") as f:
                while block:=r.read(1024*1024):
                    f.write(block);h.update(block)
            assert h.hexdigest()==expected
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16384,columns=COLS+["metrics"]):
                for r in batch.to_pylist():
                    if r["task"] not in TASKS: continue
                    k=(r["data"],r["params"],r["seed"],r["chinchilla"])
                    s=r["step"]
                    if (k,s) not in needed: continue
                    assert r["tokens"]==SUP["batch"][k[1]]*SUP["seq"]*s
                    assert math.isclose(r["compute"],6*SUP["params"][k[1]]*r["tokens"],rel_tol=1e-12)
                    m=r["metrics"]
                    if isinstance(m,str):
                        try: m=json.loads(m)
                        except json.JSONDecodeError: m=ast.literal_eval(m)
                    v=float(m["acc_raw"])
                    assert math.isfinite(v) and 0<=v<=1
                    key=(k,s,r["task"])
                    assert key not in rows
                    rows[key]=v
            path.unlink()
    assert len(rows)==len(needed)*len(TASKS)
    raw=download("https://raw.githubusercontent.com/allenai/DataDecide/"+GATE["upstream"]+"/perplexity_metrics_by_group.csv")
    assert hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()=="e71f26c1f45c3d89e6b90582ace7ffa22599f770"
    reader=csv.DictReader(io.StringIO(raw.decode()))
    cols=[c for c in reader.fieldnames if "wikitext" in c.lower().replace("_","").replace("-","")]
    assert len(cols)==1, reader.fieldnames
    column=cols[0]
    wanted={(GROUP[k],s) for k,s in needed}
    loss={}
    for r in reader:
        step=Decimal(r["step"])
        if not step.is_finite() or step != step.to_integral_value() or step < 0:
            raise ValueError(f"Nonintegral checkpoint coordinate: {r['step']!r}")
        key=(r["group"],int(step))
        if key in wanted:
            assert key not in loss
            v=float(r[column]);assert math.isfinite(v) and v>0
            loss[key]=math.log(v)
    assert len(loss)==len(wanted)
    return rows,loss,column,hashlib.sha256(raw).hexdigest()

def enrich(pairs,rows,loss):
    for r in pairs:
        k=tuple(r["run"]);size=SUP["params"][k[1]]
        factor=SUP["batch"][k[1]]*SUP["seq"]/size
        h=r["history"];o=r["origin"];d=r["destination"]
        x=(np.array(h,dtype=float)-o)*factor/10
        assert np.all(np.diff(x)>0) and x[-1]==0
        lin=np.column_stack([np.ones(5),x]);quad=np.column_stack([lin,x*x])
        wv=np.linalg.pinv(lin)[1];wa=2*np.linalg.pinv(quad)[2]
        assert np.allclose(wv@lin,[0,1],atol=1e-10)
        assert np.allclose(wa@quad,[0,0,2],atol=1e-10)
        vals=np.array([[loss[(GROUP[k],s)]]+[rows[(k,s,t)] for t in TASKS] for s in h])
        vel=wv@vals;acc=wa@vals
        dest=rows[(k,d,TASKS[0])]
        compute=6*size*SUP["batch"][k[1]]*SUP["seq"]*o
        b=[float(vals[-1,0])]
        c=b+[math.log1p(compute),math.log(size),o*factor]
        ctr=c+[float(vel[0]),float(acc[0]),float(vals[-1,1]),float(vals[:,1].mean()),float(vel[1]),float(acc[1])]
        static=ctr+vals[-1,2:].tolist()
        velocity=static+vel[2:].tolist()
        r.update({"size":size,"x":o*factor,"destination_x":d*factor,"y":dest,"history_values":vals.tolist(),
                  "loss":b,"loss_compute":c,"controls":ctr,"static":static,"velocity":velocity,
                  "acceleration":velocity+acc[2:].tolist(),"persistence":float(vals[-1,1]),"mean":float(vals[:,1].mean()),
                  "trend":float(np.clip(vals[-1,1]+vel[1],0,1)),
                  "derivative_weights":{"velocity":wv.tolist(),"acceleration":wa.tolist(),"condition_linear":float(np.linalg.cond(lin)),
                  "condition_quadratic":float(np.linalg.cond(quad)),"l1":[float(np.linalg.norm(w,1)) for w in (wv,wa)],
                  "l2":[float(np.linalg.norm(w)) for w in (wv,wa)]}})
    return pairs

def weights(rows):
    counts=collections.Counter(tuple(r["run"]) for r in rows)
    return np.array([1/(len(counts)*counts[tuple(r["run"])]) for r in rows])

def fit(train,test,key):
    x=np.array([r[key] for r in train]);z=np.array([r[key] for r in test])
    mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd==0]=1
    x=np.column_stack([np.ones(len(x)),(x-mu)/sd]);z=np.column_stack([np.ones(len(z)),(z-mu)/sd])
    y=np.array([r["y"] for r in train]);w=weights(train)
    def f(b):
        v=x@b
        return float(w@(np.logaddexp(0,v)-y*v)+.005*(b[1:]@b[1:])),x.T@(w*(expit(v)-y))+.01*np.r_[0,b[1:]]
    opt=minimize(f,np.zeros(x.shape[1]),jac=True,method="BFGS",options={"gtol":1e-10,"maxiter":1000})
    grad=float(np.linalg.norm(opt.jac))
    assert grad<=1e-7,(key,opt.message,grad)
    return np.clip(expit(z@opt.x),1e-8,1-1e-8),{"mean":mu.tolist(),"sd":sd.tolist(),"coef":opt.x.tolist(),"gradient_norm":grad}

def evaluate(train,test):
    y=np.array([r["y"] for r in test]);w=weights(test);pred={};coeff={}
    for k in MODELS: pred[k],coeff[k]=fit(train,test,k)
    for k in BASELINES: pred[k]=np.clip([r[k] for r in test],1e-8,1-1e-8)
    ll={k:-y*np.log(p)-(1-y)*np.log1p(-p) for k,p in pred.items()}
    def summary(idx):
        sub=[test[i] for i in idx];wt=weights(sub); yy=y[idx]
        out={}
        for k,p in pred.items():
            pp=p[idx];bins=[]
            for j in range(10):
                mask=np.minimum(9,np.floor(pp*10))==j
                if mask.any():
                    ww=wt[mask]/wt[mask].sum()
                    bins.append({"bin":j,"n":int(mask.sum()),"weight":float(wt[mask].sum()),"predicted":float(ww@pp[mask]),"observed":float(ww@yy[mask])})
            out[k]={"logloss":float(wt@ll[k][idx]),"brier":float(wt@(yy*(1-pp)**2+(1-yy)*pp**2)),
                    "bias":float(wt@(pp-yy)),"reliability":bins}
        return out
    def groups(fn):
        g=collections.defaultdict(list)
        for i,r in enumerate(test):g[fn(r)].append(i)
        return g
    run=groups(lambda r:tuple(r["run"]));corpus=groups(lambda r:r["run"][0])
    broad=groups(lambda r:"Falcon" if r["run"][0].startswith("Falcon") else "FineWeb")
    size=groups(lambda r:r["run"][1])
    rng=np.random.default_rng(42)
    def contrasts(g,bootstrap):
        out={}
        for a,b in CONTRASTS:
            delta=ll[a]-ll[b]
            means=np.array([weights([test[i] for i in idx])@delta[idx] for idx in g.values()])
            n=np.array([len({tuple(test[i]["run"]) for i in idx}) for idx in g.values()])
            rec={"by_group":{str(k):float(v) for k,v in zip(g,means)},"equal_run_mean":float(n@means/n.sum())}
            if bootstrap:
                pick=rng.integers(0,len(n),(20000,len(n)))
                boot=(means[pick]*n[pick]).sum(axis=1)/n[pick].sum(axis=1)
                rec["descriptive_95"]=np.quantile(boot,[.025,.975]).tolist()
            out[a+" minus "+b]=rec
        return out
    return {"metrics":summary(list(range(len(test)))),"by_size":{k:summary(v) for k,v in size.items()},
            "by_corpus":{k:summary(v) for k,v in corpus.items()},"contrasts":{"run":contrasts(run,True),"corpus":contrasts(corpus,True),
            "broad":contrasts(broad,False),"size":contrasts(size,False)},"coefficients":coeff,
            "predictions":{k:p.tolist() for k,p in pred.items()}}

def main():
    meta_bytes=pathlib.Path(sys.argv[1]).read_bytes()
    train,test=select(json.loads(meta_bytes))
    rows,loss,column,loss_sha=collect(train+test)
    enrich(train,rows,loss);enrich(test,rows,loss)
    result=evaluate(train,test)
    sensitivity={}
    for s in sorted({r["run"][1] for r in test}):
        tr=[r for r in train if r["run"][1]!=s];te=[r for r in test if r["run"][1]==s]
        sensitivity[s]={"train_n":len(tr),"test_indices":[i for i,r in enumerate(test) if r["run"][1]==s],"result":evaluate(tr,te)}
    result.update({"metadata_sha256":hashlib.sha256(meta_bytes).hexdigest(),"loss_sha256":loss_sha,"loss_column":column,
                   "revision":REV,"shard_sha256":SHAS,"train":train,"test":test,"unseen_size":sensitivity,
                   "limitations":"Retrospective checkpoint-order backtest; historical availability unverified; estimated 6ND compute; same architecture; fractional labels; descriptive clustered bootstrap."})
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"train":len(train),"test":len(test),"loss_column":column,
                      "metrics":{k:{a:v[a] for a in ("logloss","brier","bias")} for k,v in result["metrics"].items()},
                      "contrasts":result["contrasts"],"unseen_size":{s:{k:v["logloss"] for k,v in a["result"]["metrics"].items()} for s,a in sensitivity.items()}},sort_keys=True))

if __name__=="__main__":main()
