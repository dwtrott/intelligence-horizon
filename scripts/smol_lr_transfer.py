"""Frozen Smol LR transfer; see research/smol_lr_transfer_frozen.md."""
import itertools, json, math
from smol_attention_forecast import U, acquire, build, clip, sigmoid, fit, metrics, deriv, FILES

def logit(p):
    p=clip(p)
    return math.log(p)-math.log1p(-p)

def fit_offset(train,k):
    n=len(train)
    mu=[sum(r["x"][i] for r in train)/n for i in range(k)]
    sd=[max(1e-10,math.sqrt(sum((r["x"][i]-mu[i])**2 for r in train)/n)) for i in range(k)]
    def design(r): return [1]+[(r["x"][i]-mu[i])/sd[i] for i in range(k)]
    x=[design(r) for r in train]; y=[r["y"] for r in train]
    offsets=[logit(r["p"]) for r in train]
    w=[0.]*(k+1)
    for iteration in range(10000):
        err=[sigmoid(o+sum(a*b for a,b in zip(row,w)))-v for o,row,v in zip(offsets,x,y)]
        g=[sum(row[i]*e for row,e in zip(x,err))/n+(0.1*w[i] if i else 0) for i in range(k+1)]
        if max(map(abs,g))<1e-9: break
        w=[a-0.5/(k+1)*b for a,b in zip(w,g)]
    if max(map(abs,g))>1e-5: raise ValueError("offset optimizer not converged")
    return lambda r:clip(sigmoid(logit(r["p"])+sum(a*b for a,b in zip(design(r),w)))),dict(mean=mu,sd=sd,w=w,gradient=max(map(abs,g)))

def self_test():
    t=10*U; s={i*U:0.1+0.002*i+0.0001*i*i for i in [1,3,6,8,10,12]}
    d=deriv(s,t); assert abs(d[0]-0.004)<1e-12 and abs(d[1]-0.0002)<1e-12
    s[12*U]=999; assert d==deriv(s,t)
    # Mathematical unit test, not research observations.
    rows=[dict(p=p,y=p,x=[i]) for i,p in enumerate([.1,.3,.6,.9])]
    f,par=fit_offset(rows,1)
    assert max(abs(f(r)-r["p"]) for r in rows)<1e-12
    assert max(map(abs,par["w"]))<1e-12

def main():
    self_test()
    train=[r for r in build(acquire("attention_evals.csv"),acquire("attention_loss.csv")) if "(baseline)" not in r["run"] and r["step"]<=9]
    assert len(set(r["run"] for r in train))==5 and max(r["end"] for r in train)<=12*U
    specs={"drift":0,"anchored_loss_tokens":2,"anchored_history":5,"anchored_static":6,"anchored_velocity":7,"anchored_acceleration":8}
    models={}; params={}
    for name,k in specs.items(): models[name],params[name]=fit_offset(train,k)
    for name,k in [("direct_history",5),("direct_acceleration",8)]: models[name],params[name]=fit(train,k)
    # No LR acquisition until all fitted parameters are fixed.
    with open("smol_lr_frozen_fit.json","w") as f: json.dump(dict(params=params,train=train),f,sort_keys=True,indent=2)
    runs=["LR 1e-4","LR 5e-3","LR 5e-2"]
    rows=[r for r in build(acquire("lr_evals.csv"),acquire("lr_loss.csv")) if r["run"] in runs and r["step"]>=17]
    assert set(r["run"] for r in rows)==set(runs)
    assert all(r["origin"]>=17*U and r["end"]==r["origin"]+3*U for r in rows)
    ranges=[(min(r["x"][i] for r in train),max(r["x"][i] for r in train)) for i in range(8)]
    for r in rows:
        r["pred"]={"persistence":clip(r["p"]),"target_linear":clip(r["p"]+3*r["x"][3])}
        r["pred"].update({name:fn(r) for name,fn in models.items()})
        r["outside_train_support"]=[i for i,(lo,hi) in enumerate(ranges) if not lo<=r["x"][i]<=hi]
    names=list(rows[0]["pred"])
    per_run={run:{name:metrics([r for r in rows if r["run"]==run],name) for name in names} for run in runs}
    disjoint=[]
    for run in runs:
        last=-1
        for r in sorted((r for r in rows if r["run"]==run),key=lambda r:r["origin"]):
            if r["start"]>last: disjoint.append(r); last=r["end"]
    pooled={n:metrics(rows,n) for n in names}
    dis={n:metrics(disjoint,n) for n in names}
    contrasts={}
    for a,b in [("persistence","anchored_acceleration"),("target_linear","anchored_acceleration"),("anchored_history","anchored_acceleration"),("anchored_static","anchored_velocity"),("anchored_velocity","anchored_acceleration"),("anchored_static","anchored_acceleration"),("direct_acceleration","anchored_acceleration"),("persistence","drift")]:
        d={run:per_run[run][a]["log_loss"]-per_run[run][b]["log_loss"] for run in runs}
        vals=sorted(sum(v)/3 for v in itertools.product(d.values(),repeat=3))
        contrasts[a+" minus "+b]=dict(pooled=pooled[a]["log_loss"]-pooled[b]["log_loss"],disjoint=dis[a]["log_loss"]-dis[b]["log_loss"],run_deltas=d,bootstrap_exact_discrete_95_descriptive=[vals[math.floor(.025*(len(vals)-1))],vals[math.ceil(.975*(len(vals)-1))]])
    report=dict(protocol="research/smol_lr_transfer_frozen.md",source_hashes=FILES,train_count=len(train),params=params,train_support=ranges,test=pooled,per_run=per_run,disjoint=dis,contrasts=contrasts,missing_origins={run:sorted(set(range(17,28))-{r["step"] for r in rows if r["run"]==run}) for run in runs},forecasts=rows)
    with open("smol_lr_transfer_results.json","w") as f: json.dump(report,f,sort_keys=True,indent=2); f.write("\n")

if __name__=="__main__": main()
