"""Frozen Smol attention proxy pilot; see research/smol_attention_frozen.md."""
import csv, io, json, math, hashlib, urllib.request, random
from collections import defaultdict
from smol_schema_gate import BASE, FILES, CAP, inspect
U=1572864000
TARGET="arc"
PRE=("piqa","openbookqa","winogrande")
EPS=1e-5

def solve(a,b):
    m=[list(row)+[v] for row,v in zip(a,b)]
    n=len(b)
    for i in range(n):
        k=max(range(i,n),key=lambda j:abs(m[j][i]))
        m[i],m[k]=m[k],m[i]
        v=m[i][i]
        if abs(v)<1e-12: raise ValueError("singular system")
        m[i]=[x/v for x in m[i]]
        for j in range(n):
            if j!=i:
                v=m[j][i]
                m[j]=[x-v*y for x,y in zip(m[j],m[i])]
    return [row[-1] for row in m]

def deriv(series,t):
    times=sorted(k for k in series if k<=t)[-5:]
    if len(times)!=5 or times[-1]!=t: return None
    x=[(k-t)/U for k in times]
    y=[series[k] for k in times]
    a=[[sum(v**(i+j) for v in x) for j in range(3)] for i in range(3)]
    b=[sum(v**i*z for v,z in zip(x,y)) for i in range(3)]
    w=solve(a,b)
    return w[1],2*w[2],times[0]

def acquire(name):
    with urllib.request.urlopen(BASE+name,timeout=20) as r: raw=r.read(CAP+1)
    inspect(raw,FILES[name])
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

def build(ev,ls):
    cells=defaultdict(list)
    for r in ev:
        cells[r["run_name"],r["metric"],int(float(r["tokens"]))].append(float(r["value"]))
    series=defaultdict(dict)
    for (run,metric,t),v in cells.items():
        if len(v)==1:
            if not 0<=v[0]<=1: raise ValueError("not probability")
            series[run,metric][t]=v[0]
    losses=defaultdict(dict)
    for r in ls:
        run,t,v=r["run_name"],int(float(r["tokens"])),float(r["loss"])
        if t in losses[run] or not math.isfinite(v): raise ValueError("invalid loss")
        losses[run][t]=v
    out=[]
    for run in sorted(losses):
        for s in list(range(5,10))+list(range(17,28)):
            t=s*U; future=t+3*U
            target=series[run,TARGET]
            if t not in target or future not in target: continue
            d=deriv(target,t)
            ps=[series[run,m] for m in PRE]
            ds=[deriv(p,t) for p in ps]
            if d is None or any(v is None for v in ds): continue
            lt=max((k for k in losses[run] if k<=t),default=-U)
            if t-lt>U: continue
            f=[losses[run][lt],math.log(t/U),target[t],d[0],d[1],
               sum(p[t] for p in ps)/3,sum(v[0] for v in ds)/3,sum(v[1] for v in ds)/3]
            out.append(dict(run=run,step=s,origin=t,end=future,start=min(d[2],lt,*[v[2] for v in ds]),x=f,y=target[future],p=target[t]))
    return out

def sigmoid(x):
    return 1/(1+math.exp(-max(-40,min(40,x))))

def clip(x): return max(EPS,min(1-EPS,x))

def fit(train,k):
    n=len(train)
    mu=[sum(r["x"][i] for r in train)/n for i in range(k)]
    sd=[max(1e-10,math.sqrt(sum((r["x"][i]-mu[i])**2 for r in train)/n)) for i in range(k)]
    def design(r): return [1]+[(r["x"][i]-mu[i])/sd[i] for i in range(k)]
    x=[design(r) for r in train]; y=[r["y"] for r in train]
    w=[0.]*(k+1)
    # Convex soft-label logistic objective, fixed regularization.
    for iteration in range(5000):
        err=[sigmoid(sum(a*b for a,b in zip(row,w)))-v for row,v in zip(x,y)]
        g=[sum(row[i]*e for row,e in zip(x,err))/n+(0.1*w[i] if i else 0) for i in range(k+1)]
        if max(map(abs,g))<1e-9: break
        w=[a-0.5/(k+1)*b for a,b in zip(w,g)]
    if max(map(abs,g))>1e-5: raise ValueError("optimizer not converged")
    return lambda r:clip(sigmoid(sum(a*b for a,b in zip(design(r),w)))),dict(mean=mu,sd=sd,w=w,gradient=max(map(abs,g)))

def metrics(rows,name):
    p=[r["pred"][name] for r in rows]; y=[r["y"] for r in rows]; n=len(y)
    ll=sum(-b*math.log(a)-(1-b)*math.log1p(-a) for a,b in zip(p,y))/n
    bias=sum(a-b for a,b in zip(p,y))/n
    mse=sum((a-b)**2 for a,b in zip(p,y))/n
    ece=sum(abs(sum(a-b for a,b in zip(p,y) if min(9,int(10*a))==i)) for i in range(10))/n
    return dict(n=n,log_loss=ll,bias=bias,mse=mse,ece=ece)

def main():
    # Exact polynomial with irregular points and future-only mutation check.
    t=10*U; s={i*U:0.1+0.002*i+0.0001*i*i for i in [1,3,6,8,10,12]}
    d=deriv(s,t); assert abs(d[0]-0.004)<1e-12 and abs(d[1]-0.0002)<1e-12
    s[12*U]=999; assert d==deriv(s,t)
    ev=acquire("attention_evals.csv"); ls=acquire("attention_loss.csv")
    rows=build(ev,ls); runs=sorted(set(r["run_name"] for r in ls))
    assert len(runs)==6
    models={"loss_tokens":2,"target_history":5,"static_precursor":6,"velocity":7,"acceleration":8}
    names=["persistence"]+list(models); results=[]; fits={}
    for run in runs:
        train=[r for r in rows if r["run"]!=run and r["step"]<=9]
        test=[r for r in rows if r["run"]==run and r["step"]>=17]
        assert train and test and all(any(r["run"]==other for r in train) for other in runs if other!=run)
        assert max(r["end"] for r in train)<=12*U
        fits[run]={}
        for r in test: r["pred"]={"persistence":clip(r["p"])}
        for name,k in models.items():
            fn,params=fit(train,k); fits[run][name]=params
            for r in test: r["pred"][name]=fn(r)
        results.extend(test)
    by_run={run:{name:metrics([r for r in results if r["run"]==run],name) for name in names} for run in runs}
    disjoint=[]
    for run in runs:
        last=-1
        for r in sorted((r for r in results if r["run"]==run),key=lambda r:r["origin"]):
            if r["start"]>last: disjoint.append(r); last=r["end"]
    contrasts={}
    rng=random.Random(20261202)
    for a,b in [("static_precursor","velocity"),("velocity","acceleration"),("target_history","acceleration"),("persistence","acceleration")]:
        delta={run:by_run[run][a]["log_loss"]-by_run[run][b]["log_loss"] for run in runs}
        # Descriptive run resampling; folds share fit data.
        vals=sorted(sum(rng.choice(list(delta.values())) for _ in runs)/len(runs) for _ in range(10000))
        contrasts[a+" minus "+b]={"run_deltas":delta,"equal_run_bootstrap_95_descriptive":[vals[250],vals[9749]],"disjoint_delta":metrics(disjoint,a)["log_loss"]-metrics(disjoint,b)["log_loss"]}
    report={"protocol":"research/smol_attention_frozen.md","source_hashes":{k:v for k,v in FILES.items() if k.startswith("attention")},"train_counts":{run:sum(r["run"]!=run and r["step"]<=9 for r in rows) for run in runs},"test":{name:metrics(results,name) for name in names},"per_run":by_run,"disjoint":{name:metrics(disjoint,name) for name in names},"contrasts":contrasts,"fits":fits,"forecasts":results}
    with open("smol_attention_results.json","w") as f: json.dump(report,f,indent=2,sort_keys=True); f.write("\n")

if __name__=="__main__": main()
