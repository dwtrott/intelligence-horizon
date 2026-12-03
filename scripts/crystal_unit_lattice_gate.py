"""Training-only count-lattice gate; no scores disclosed on rejection."""
import hashlib, json, sys, urllib.request
from pathlib import Path
from crystal_checkpoint_order_pilot import STEPS, KEYS, QUERY, finite, run, write

COUNTS = dict(zip(KEYS[:3], (1319,2376,10042)))
CUTOFF=208721
TOL=1e-5

def acquire(b):
    body=json.dumps(dict(query=QUERY,variables=dict(project="CrystalCoder",entity="llm360",name="zpple93c",specs=[json.dumps(dict(keys=["_step",k],samples=b)) for k in KEYS]))).encode()
    req=urllib.request.Request("https://api.wandb.ai/graphql",data=body,headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon-crystal-unit/1"})
    with urllib.request.urlopen(req,timeout=45) as f: d=json.load(f)
    if d.get("errors"): raise ValueError("GraphQL error")
    out={}
    for k,rows in zip(KEYS,d["data"]["project"]["run"]["sampledHistory"],strict=True):
        if isinstance(rows,str): rows=json.loads(rows)
        if len(rows)>=b: raise ValueError("truncated history")
        a={}
        for x in rows:
            s,v=x.get("_step"),x.get(k)
            if not finite(s) or int(s)!=s or not finite(v): continue
            s=int(s)
            if s in a and a[s]!=v: raise ValueError("duplicate conflict")
            a[s]=v
        if sorted(a)!=STEPS: raise ValueError("support drift "+k)
        out[k]=[a[s] for s in STEPS]
    return dict(run="llm360/CrystalCoder/zpple93c",steps=STEPS,metrics=out)

def diagnostic(values,n,d):
    p=[v/d for v in values]
    err=max(abs(n*x-round(n*x)) for x in p)
    return dict(max_count_error=err,in_range=all(0<=x<=1 for x in p),passed=all(0<=x<=1 for x in p) and err<=TOL)

def gate(raw):
    assert raw["steps"]==STEPS
    out={}; div={}; train_idx=[i for i,s in enumerate(STEPS) if s<=CUTOFF]
    for k,n in COUNTS.items():
        v=[raw["metrics"][k][i] for i in train_idx]
        checks={str(d):diagnostic(v,n,d) for d in (1,100)}
        ok=[int(d) for d,c in checks.items() if c["passed"]]
        out[k]=dict(n=n,distinct=len(set(v)),checks=checks)
        if len(set(v))>=10 and len(ok)==1: div[k]=ok[0]
    audit=dict(training=out,divisors=div,training_coordinates=len(train_idx),raw_sha256=hashlib.sha256((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest())
    if len(div)!=len(COUNTS): return None,dict(audit,status="rejected_training_unit_gate")
    validation={k:diagnostic([raw["metrics"][k][i] for i,s in enumerate(STEPS) if s>CUTOFF],n,div[k])["passed"] for k,n in COUNTS.items()}
    if not all(validation.values()): return None,dict(audit,status="rejected_test_lattice_validation",test_validation=validation)
    panel=dict(raw,metrics={k:[v/div.get(k,1) for v in values] for k,values in raw["metrics"].items()})
    return panel,dict(audit,status="passed_conditional_lattice",test_validation=validation)

if __name__=="__main__":
    raw=acquire(2000); other=acquire(4000)
    if raw!=other: raise ValueError("unstable history")
    panel,audit=gate(raw)
    write("crystal_unit_audit.json",audit)
    print("UNIT_AUDIT "+json.dumps(audit,sort_keys=True))
    if panel is not None:
        write("crystal_raw.json",raw)
        write("crystal_panel.json",panel)
        result=run(panel)
        result["input_sha256"]=hashlib.sha256(Path("crystal_panel.json").read_bytes()).hexdigest()
        write("crystal_results.json",result)
        write("crystal_results_repeat.json",dict(run(panel),input_sha256=result["input_sha256"]))
        assert Path("crystal_results.json").read_bytes()==Path("crystal_results_repeat.json").read_bytes()
        for p in ("crystal_raw.json","crystal_panel.json","crystal_results.json"):
            print("ARCHIVE "+p+" "+Path(p).read_text().strip())
