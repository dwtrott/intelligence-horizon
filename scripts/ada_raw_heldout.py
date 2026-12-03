"""Acquire and score frozen held-out runs; no fitting or parameter selection."""
import hashlib, json, sys, urllib.request
from pathlib import Path
import numpy as np
from ada_raw_training_acquire import BASE, COVERAGE_SHA, REV, parse
from ada_raw_train_fit import derivatives, logit, sigmoid

TEST = ("grpo_n32", "reinforce_ada_n8_normstdtrue")
FIT_BLOB = "c43460c85c12fc7e02ee1a435135670d8d3ba311"

def read_inputs(coverage, fit, run):
    b=Path(coverage).read_bytes()
    if hashlib.sha256(b).hexdigest()!=COVERAGE_SHA or run not in TEST:
        raise ValueError("Unexpected coverage or run")
    f=Path(fit).read_bytes()
    if hashlib.sha1(("blob "+str(len(f))+"\0").encode()+f).hexdigest()!=FIT_BLOB:
        raise ValueError("Frozen fit mismatch")
    j=json.loads(b); frozen=json.loads(f)
    if j["revision"]!=REV or not j["coverage_gate_passed"]:
        raise ValueError("Coverage gate failed")
    entries=[e for e in j["files"] if e["split"]=="test" and e["path"].split("/")[0]==run]
    expected={f"{run}/{task}/global_step_{t}/merged_data_score.jsonl"
              for task,end in (("minerva_math",900),("olympiadbench",1000))
              for t in range(350,end+1,50)}
    if len(entries)!=26 or {e["path"] for e in entries}!=expected or sum(e["metadata"]["bytes"] for e in entries)>2_000_000_000:
        raise ValueError("Frozen test paths or byte cap failed")
    return entries,frozen

def score(data, params, run):
    def metrics(y,p):
        p=np.clip(p,1e-6,1-1e-6); y=np.asarray(y)
        return dict(log_loss=float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),squared_error=float(np.mean((y-p)**2)),bias=float(np.mean(p-y)))
    out=[]
    for o in range(550,901,50):
        ts=list(range(o-200,o+1,50))
        c=np.stack([data["minerva_math",t] for t in ts])
        yc=np.stack([data["olympiadbench",t] for t in ts])
        y=yc.mean(axis=1)/64; a=float(y[-1]); target=data["olympiadbench",o+100]/64
        f=dict(step=o/100,target=a,target_slope=float(np.polyfit((np.array(ts)-o)/100,y,1)[0]),minerva=float(c[-1].mean()/64),**derivatives(ts,c))
        pred={"persistence":a}; shifts={"persistence":0.}
        for name,m in params.items():
            z=(np.array([f[k] for k in m["columns"]])-m["mean"])/m["scale"]
            shift=float(np.r_[1,z]@np.asarray(m["beta"])); shifts[name]=shift
            pred[name]=float(sigmoid(logit(a)+shift))
        item_origin=(yc[-1]+.5)/65
        detail={}
        for name,p in pred.items():
            q=sigmoid(logit(item_origin)+shifts[name])
            b=np.minimum(9,(q*10).astype(int))
            bins=[dict(bin=i,n=int((b==i).sum()),prediction_sum=float(q[b==i].sum()),actual_sum=float(target[b==i].sum())) for i in range(10) if (b==i).any()]
            detail[name]=dict(aggregate=metrics(target.mean(),p),item=metrics(target,q),item_bins=bins)
        out.append(dict(run=run,origin=o,destination=o+100,past=ts,features=f,actual=float(target.mean()),predictions=pred,metrics=detail))
    return out

def main():
    coverage,fit,run,output=sys.argv[1:]
    entries,frozen=read_inputs(coverage,fit,run)
    data={}; panels={}; files={}
    for entry in entries:
        path=entry["path"]; meta=entry["metadata"]; _,task,s,_=path.split("/"); t=int(s.split("_")[-1])
        req=urllib.request.Request(BASE+path,headers={"Accept-Encoding":"identity","User-Agent":"intelligence-horizon-frozen-test/1"})
        with urllib.request.urlopen(req,timeout=60) as stream:
            if stream.status!=200: raise ValueError("Incomplete download")
            items=parse(stream,meta["bytes"],meta["lfs_sha256"])
        ids=sorted(items)
        expected=frozen["items"][task]
        if len(ids)!=expected or panels.setdefault(task,ids)!=ids:
            raise ValueError("Item identity or panel mismatch")
        data[task,t]=np.array([items[k] for k in ids],dtype=float)
        files[path]=dict(metadata=meta,n=64,counts=items)
        print("Verified",path,len(ids),flush=True)
    report=dict(run=run,revision=REV,fit_blob=FIT_BLOB,coverage_sha256=COVERAGE_SHA,split="test",files=files,
                rows=score(data,frozen["parameters"],run),warning="Raw-score proxy, no fitted test parameters or model selection; related RL runs, grading and independence unverified.")
    Path(output).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
