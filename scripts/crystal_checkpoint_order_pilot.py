"""Frozen checkpoint-order-only pilot. See protocols/crystal_checkpoint_order_pilot.md."""
import hashlib,json,math,pathlib,sys,urllib.request
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from olmo_sampled_coverage import QUERY
STEPS=[82721,85721,88721,91721,94721,97721,100721,103721,106721,109721,112721,115721,118721,121721,124721,130721,133721,136721,139721,142721,145721,148721,151721,154721,157721,160721,163721,166721,169721,172721,175721,178721,181721,184721,187721,190721,193721,196721,199721,202721,205721,208721,211721,214721,217721,220721,223721,226721,229721,232721,247721,250721,253721,259721,262721,265721,268721,271721,274721,277721,280721,283721,286721,289721,292721,294108]
KEYS=["GSM8K 5 shot","ARC-E 0 shot","HellaSwag 0 shot","_timestamp"]
def finite(x): return type(x) in (int,float) and math.isfinite(x)
def acquire(b):
    body=json.dumps(dict(query=QUERY,variables=dict(project="CrystalCoder",entity="llm360",name="zpple93c",specs=[json.dumps(dict(keys=["_step",k],samples=b)) for k in KEYS]))).encode()
    req=urllib.request.Request("https://api.wandb.ai/graphql",data=body,headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon-crystal/1"})
    with urllib.request.urlopen(req,timeout=45) as f: d=json.load(f)
    if d.get("errors"): raise ValueError("GraphQL errors")
    out={}
    for k,rows in zip(KEYS,d["data"]["project"]["run"]["sampledHistory"],strict=True):
        if isinstance(rows,str): rows=json.loads(rows)
        if len(rows)>=b: raise ValueError("truncated history")
        a={}
        for x in rows:
            s,v=x.get("_step"),x.get(k)
            if not finite(s) or int(s)!=s or not finite(v): continue
            s=int(s)
            if k!="_timestamp" and not 0<=v<=1: raise ValueError("nonprobability")
            if s in a and a[s]!=v: raise ValueError("duplicate conflict")
            a[s]=v
        if sorted(a)!=STEPS: raise ValueError("support drift "+k+" "+str(sorted(a)))
        out[k]=[a[s] for s in STEPS]
    return dict(run="llm360/CrystalCoder/zpple93c",steps=STEPS,metrics=out)
def der(t,y):
    x=(np.array(t)-t[-1])/3000
    A=np.column_stack([np.ones(len(x)),x,x*x/2])
    c=np.linalg.lstsq(A,y,rcond=None)[0]
    return c[1:]
def build(panel):
    assert panel["steps"]==STEPS
    y,a,b,ts=[panel["metrics"][k] for k in KEYS]
    assert all(len(v)==66 for v in (y,a,b,ts))
    assert all(finite(v) and 0<=v<=1 for c in (y,a,b) for v in c)
    assert all(finite(v) for v in ts)
    out=[]
    for j in range(4,len(STEPS)-2):
        t=STEPS[j-4:j+1];v=y[j-4:j+1];p=a[j-4:j+1];q=b[j-4:j+1]
        dv,dp,dq=der(t,v),der(t,p),der(t,q)
        out.append(dict(origin=t[-1],destination=STEPS[j+2],y=y[j+2],persist=v[-1],anchor=float(np.mean(v)),timestamp_origin=ts[j],timestamp_destination=ts[j+2],history_timestamp_after_origin=sum(ti>ts[j] for ti in ts[j-4:j+1]),x=[math.log1p(t[-1]/3000),v[-1],float(np.mean(v)),*dv,p[-1],float(np.mean(p)),q[-1],float(np.mean(q)),dp[0],dq[0],dp[1],dq[1]]))
    tr=[r for r in out if r["destination"]<=208721];te=[r for r in out if r["origin"]>=208721]
    assert (len(tr),len(te))==(36,23)
    return tr,te
def clip(p): return np.clip(p,1e-5,1-1e-5)
def fit(tr,te,n):
    x=np.array([r["x"][:n] for r in tr]);z=np.array([r["x"][:n] for r in te])
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
    x=np.column_stack([np.ones(len(x)),(x-mu)/sd]);z=np.column_stack([np.ones(len(z)),(z-mu)/sd])
    y=np.array([r["y"] for r in tr]);o=logit(clip([r["anchor"] for r in tr]));ot=logit(clip([r["anchor"] for r in te]))
    pen=np.r_[.01,np.repeat(.1,n)]
    def obj(b):
        a=o+x@b
        return np.mean(np.logaddexp(0,a)-y*a)+.5*np.dot(pen,b*b)
    def jac(b): return x.T@(expit(o+x@b)-y)/len(y)+pen*b
    def hess(b):
        p=expit(o+x@b)
        return x.T@((p*(1-p))[:,None]*x)/len(y)+np.diag(pen)
    a=minimize(obj,np.zeros(n+1),jac=jac,method="BFGS",options={"gtol":1e-10})
    b=minimize(obj,np.zeros(n+1),jac=jac,hess=hess,method="trust-exact",options={"gtol":1e-10})
    pa=expit(ot+z@a.x);pb=expit(ot+z@b.x)
    gap=float(np.max(abs(pa-pb)));grad=float(max(np.linalg.norm(jac(a.x)),np.linalg.norm(jac(b.x))))
    if gap>1e-6 or grad>1e-7: raise ValueError("optimizer check failed")
    return pa.tolist(),dict(gap=gap,gradient=grad,coef=a.x.tolist(),mean=mu.tolist(),scale=sd.tolist())
def run(panel):
    tr,te=build(panel)
    preds={k:[r[k] for r in te] for k in ("anchor","persist")};fits={}
    for k,n in (("history_step",5),("static",9),("velocity",11),("acceleration",13)):
        preds[k],fits[k]=fit(tr,te,n)
    y=np.array([r["y"] for r in te]);loss={};metrics={}
    for k,pp in preds.items():
        p=clip(pp);ll=-y*np.log(p)-(1-y)*np.log1p(-p);loss[k]=ll
        bins=[]
        for j in range(5):
            mask=(p>=j/5)&(p<(j+1)/5)
            bins.append(dict(n=int(mask.sum()),forecast=float(p[mask].mean()) if mask.any() else None,observed=float(y[mask].mean()) if mask.any() else None))
        metrics[k]=dict(logloss=float(ll.mean()),brier=float(np.mean(p*p-2*p*y+y)),calibration_bias=float(np.mean(p-y)),reliability=bins)
    rng=np.random.default_rng(2718);n=len(y);idx=((rng.integers(0,n,(10000,math.ceil(n/4)))[:,:,None]+np.arange(4))%n).reshape(10000,-1)[:,:n]
    diff={}
    for a,b in (("history_step","static"),("static","velocity"),("velocity","acceleration"),("persist","velocity"),("persist","acceleration"),("anchor","velocity"),("anchor","acceleration")):
        d=loss[a]-loss[b];diff[a+"-"+b]=dict(mean=float(d.mean()),interval=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    ts=panel["metrics"]["_timestamp"]
    timing=dict(timestamp_inversions=sum(b<a for a,b in zip(ts,ts[1:])),train_history_after_origin=sum(r["history_timestamp_after_origin"]>0 for r in tr),test_history_after_origin=sum(r["history_timestamp_after_origin"]>0 for r in te),train_destination_before_origin=sum(r["timestamp_destination"]<r["timestamp_origin"] for r in tr),test_destination_before_origin=sum(r["timestamp_destination"]<r["timestamp_origin"] for r in te),last_train_destination_timestamp=max(r["timestamp_destination"] for r in tr),first_test_origin_timestamp=min(r["timestamp_origin"] for r in te))
    return dict(scope="checkpoint-order-only, one trajectory, no actual loss or physical compute, no availability proof",metrics=metrics,improvements=diff,timing=timing,train=tr,test=[dict(r,predictions={k:v[i] for k,v in preds.items()}) for i,r in enumerate(te)],fits=fits)
def write(p,obj): pathlib.Path(p).write_text(json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n")
if __name__=="__main__":
    if sys.argv[1]=="acquire":
        a,b=acquire(2000),acquire(4000)
        if a!=b: raise ValueError("unstable histories")
        write(sys.argv[2],a)
    else:
        panel=json.loads(pathlib.Path(sys.argv[2]).read_text())
        result=run(panel);result["input_sha256"]=hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()
        write(sys.argv[3],result)
        print(json.dumps({k:result[k] for k in ("metrics","improvements","timing")},sort_keys=True))
