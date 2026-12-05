import sys, json, zipfile, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

ROOT=Path(sys.argv[1]); OUT=Path(sys.argv[2]); OUT.mkdir(exist_ok=True,parents=True)
def read(id,name,sha):
    p=ROOT/f'github-actions-artifact-{id}.zip'; assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    with zipfile.ZipFile(p) as z: return json.loads(z.read(name))
D=read('15765220501','controlled.json','21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af')
O=read('15776037698','results.json','1313ddb31870c0621917bbc298c83bc511b04a0db9564ccb43f1047feda2e1f0')
def normalize(rows,olmo):
    out=[]
    for r in rows:
        f=r['features'] if olmo else r
        z=np.array([O['panel'][str(t)] for t in range(r['origin']-16000,r['origin']+1,4000)] if olmo else r['history_values'])
        assert r['destination']>r['origin'] and (olmo or max(r['history'])==r['origin'])
        out.append(dict(run=('OLMo2-13B',) if olmo else tuple(r['run']),origin=r['origin'],dest=r['destination'],y=r['y'],past=z[:,1].tolist(),c=f['controls']+[4 if olmo else r['horizon']/10],p=f['velocity'][-6:]))
    return out

def weights(rows):
    n=Counter(r['run'] for r in rows); return np.array([1/(len(n)*n[r['run']]) for r in rows])
def standard(x,z):
    m=x.mean(0); s=x.std(0); keep=s>1e-10; s=np.where(keep,s,1); return (x-m)/s*keep,(z-m)/s*keep

def design(tr,te):
    a,b=standard(*[np.array([r['c']+r['p'] for r in rows]) for rows in (tr,te)])
    n=len(tr[0]['c']); target=2 if n==9 else 6
    def expand(x):
        c=x[:,:n]; p=x[:,n:]; base=np.column_stack([c]+[c[:,i]*c[:,j] for i in range(n) for j in range(i,n)])
        add=np.column_stack([base,p,p*p]); cross=np.column_stack([add]+[p[:,i]*p[:,j] for i in range(6) for j in range(i+1,6) if i%3!=j%3]+[p[:,i]*c[:,target] for i in range(6)])
        return [base,add,cross]
    return [standard(x,z) for x,z in zip(expand(a),expand(b))]

def fit(x,z,y,w):
    x=np.column_stack([np.ones(len(x)),x]); z=np.column_stack([np.ones(len(z)),z]); reg=np.r_[0,np.full(x.shape[1]-1,.1)]
    def fg(b):
        v=x@b; return float(w@(np.logaddexp(0,v)-y*v)+.5*np.dot(reg,b*b)),x.T@(w*(expit(v)-y))+reg*b
    b=np.zeros(x.shape[1]); b[0]=np.log(np.clip(w@y,1e-8,1-1e-8)/np.clip(1-w@y,1e-8,1-1e-8))
    sol=minimize(fg,b,jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':2000}); grad=np.linalg.norm(fg(sol.x)[1],ord=np.inf); assert grad<1e-7,grad
    # independent Newton stationarity/prediction check
    for i in range(30):
        p=expit(x@b); g=fg(b)[1]
        if np.max(np.abs(g))<1e-12: break
        b-=np.linalg.solve(x.T@((w*p*(1-p))[:,None]*x)+np.diag(reg),g)
    assert np.max(np.abs(fg(b)[1]))<1e-10
    err=float(np.max(np.abs(expit(z@b)-expit(z@sol.x)))); assert err<1e-6,err
    return expit(z@b),err

def score(tr,te,olmo,event=False):
    y=np.array([r['y'] for r in tr]); yy=np.array([r['y'] for r in te]); threshold=None
    if event:
        threshold=float(np.quantile(y,.9,method='higher'))
        tr=[r for r in tr if r['past'][-1]<threshold]; te=[r for r in te if r['past'][-1]<threshold]
        y=np.array([r['y']>=threshold for r in tr],float); yy=np.array([r['y']>=threshold for r in te],float)
        counts=dict(threshold=threshold,train_n=len(y),train_events=int(y.sum()),test_n=len(yy),test_events=int(yy.sum()))
        if len(set(y))<2 or len(set(yy))<2:return dict(counts=counts,blocked='No two-class support')
    else:counts=dict(train_n=len(y),test_n=len(yy))
    w,wt=weights(tr),weights(te)
    if event:
        pred=dict(prevalence=np.full(len(te),(w@y*len(y)+.5)/(len(y)+1)),historical=np.array([(sum(v>=threshold for v in r['past'])+.5)/(len(r['past'])+1) for r in te]))
    else:pred=dict(persistence=np.array([r['past'][-1] for r in te]),historical=np.array([np.mean(r['past']) for r in te]))
    errors={}
    for k,(x,z) in zip(('null','additive','interactions'),design(tr,te)):pred[k],errors[k]=fit(x,z,y,w)
    losses={}; metrics={}
    for k,p in pred.items():
        p=np.clip(p,1e-8,1-1e-8); pred[k]=p; loss=-yy*np.log(p)-(1-yy)*np.log1p(-p); losses[k]=loss
        metrics[k]=dict(logloss=float(wt@loss),brier=float(wt@(p*p+yy*(1-2*p))),bias=float(wt@(p-yy)))
    rng=np.random.default_rng(20261203); groups={r['run'] for r in te}; groups=sorted(groups); contrasts={}
    for a,b in [('null','additive'),('additive','interactions'),('null','interactions'),('historical','interactions')]:
        delta=losses[a]-losses[b]
        if not olmo:
            v=np.array([np.mean([d for d,r in zip(delta,te) if r['run']==g]) for g in groups]); samples=v[rng.integers(len(v),size=(20000,len(v)))].mean(1)
        else:
            origins=np.array([r['origin'] for r in te]); seg=np.split(np.arange(len(te)),np.flatnonzero(np.diff(origins)!=4000)+1); ids=[]
            for s in seg:
                n=len(s); l=min(n,4); d=(rng.integers(n,size=(20000,int(np.ceil(n/l)),1))+np.arange(l))%n; ids.append(s[d.reshape(20000,-1)[:,:n]])
            samples=delta[np.concatenate(ids,axis=1)].mean(1)
        contrasts[a+'-'+b]=dict(delta=float(wt@delta),interval=np.quantile(samples,[.025,.975]).tolist())
    return dict(counts=counts,metrics=metrics,contrasts=contrasts,optimizer_max_prediction_error=max(errors.values()),test=[dict(run=r['run'],origin=r['origin'],destination=r['dest'],y=float(y),predictions={k:float(p[i]) for k,p in pred.items()}) for i,(r,y) in enumerate(zip(te,yy))])

T,E=normalize(D['train'],False),normalize(D['test'],False); OT,OE=normalize(O['train'],True),normalize(O['test'],True)
sets={'DataDecide':(T,E,False),'DataDecide-unseen530':([r for r in T if r['run'][1]!='530M'],[r for r in E if r['run'][1]=='530M'],False),'OLMo2':(OT,OE,True)}
# Check exact frozen subset and split sizes, before scoring.
assert len(T)==352 and len(E)==117 and len(OT)==63 and len(OE)==28
assert len(sets['DataDecide-unseen530'][1])==117
result={k:{'accuracy':score(t,e,o),'threshold':score(t,e,o,True)} for k,(t,e,o) in sets.items()}
(OUT/'results.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
summary={k:{n:{a:b for a,b in v.items() if a!='test'} for n,v in r.items()} for k,r in result.items()}
(OUT/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
print(json.dumps(summary,sort_keys=True))
