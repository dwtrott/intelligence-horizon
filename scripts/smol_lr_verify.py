"""Independent replay of archived Smol LR fit and held-out predictions.
Usage: python smol_lr_verify.py /path/to/extracted/artifact
Requires numpy/scipy. Does not reproduce raw acquisition or feature extraction.
"""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
for line in (root/'checksums.txt').read_text().splitlines():
    h,name=line.split(); assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
f=json.loads((root/'smol_lr_frozen_fit.json').read_text()); j=json.loads((root/'smol_lr_transfer_results.json').read_text())
assert f['params']==j['params']; train=f['train']; test=j['forecasts']; U=1572864000
assert len(train)==25 and len(test)==13
assert len({r['run'] for r in train})==5 and len({r['run'] for r in test})==3
assert not ({r['run'] for r in train}&{r['run'] for r in test})
assert all('(baseline)' not in r['run'] for r in train+test)
assert max(r['end'] for r in train)<=12*U and min(r['origin'] for r in test)>=17*U
assert all(r['start']<=r['origin']<r['end']==r['origin']+3*U for r in train+test)
x=np.array([r['x'] for r in train]); xt=np.array([r['x'] for r in test]); y=np.array([r['y'] for r in train]); yt=np.array([r['y'] for r in test]); p=np.array([r['p'] for r in train]); pt=np.array([r['p'] for r in test]); clip=lambda a:np.clip(a,1e-5,1-1e-5)
errors={}; optimal_errors={}; gradients={}; pred={'persistence':clip(pt),'target_linear':clip(pt+3*xt[:,3])}
for name,par in f['params'].items():
    k=len(par['mean']); mu=x[:,:k].mean(axis=0); sd=np.maximum(1e-10,x[:,:k].std(axis=0))
    assert np.allclose(mu,par['mean'],atol=1e-12) and np.allclose(sd,par['sd'],atol=1e-12)
    z=np.column_stack([np.ones(len(x)),(x[:,:k]-mu)/sd]); zt=np.column_stack([np.ones(len(xt)),(xt[:,:k]-mu)/sd]); w=np.array(par['w']); offset=0 if name.startswith('direct_') else logit(clip(p)); ot=0 if name.startswith('direct_') else logit(clip(pt))
    def fun(w):
        a=offset+z@w; return np.mean(np.logaddexp(0,a)-y*a)+.05*np.sum(w[1:]**2)
    def grad(w): return z.T@(expit(offset+z@w)-y)/len(y)+np.r_[0,.1*w[1:]]
    gradients[name]=float(np.max(np.abs(grad(w)))); assert gradients[name]<1e-5
    sol=minimize(fun,np.zeros(k+1),jac=grad,method='BFGS',options={'gtol':1e-11,'maxiter':1000})
    assert np.max(np.abs(grad(sol.x)))<1e-7
    optimal_errors[name]=float(np.max(np.abs(clip(expit(ot+zt@sol.x))-clip(expit(ot+zt@w)))))
    assert optimal_errors[name]<1e-5
    pred[name]=clip(expit(ot+zt@w))
for name,v in pred.items():
    errors[name]=float(np.max(np.abs(v-np.array([r['pred'][name] for r in test])))); assert errors[name]<1e-12
runs=sorted({r['run'] for r in test}); masks={r:np.array([t['run']==r for t in test]) for r in runs}; ds=np.zeros(len(test),dtype=bool)
for run in runs:
    last=-1
    for i in sorted(np.flatnonzero(masks[run]),key=lambda i:test[i]['origin']):
        if test[i]['start']>last: ds[i]=True; last=test[i]['end']
loss={name:-(yt*np.log(v)+(1-yt)*np.log1p(-v)) for name,v in pred.items()}
for mask,report in [(np.ones(len(test),dtype=bool),j['test']),(ds,j['disjoint'])]+[(masks[r],j['per_run'][r]) for r in runs]:
    for name,v in pred.items():
        a=v[mask]; b=yt[mask]; e=a-b; bins=np.minimum(9,(10*a).astype(int))
        m=dict(n=int(mask.sum()),log_loss=loss[name][mask].mean(),bias=e.mean(),mse=np.mean(e**2),ece=sum(abs(e[bins==i].sum()) for i in range(10))/len(e))
        assert all(abs(m[k]-report[name][k])<1e-12 for k in m)
for label,c in j['contrasts'].items():
    a,b=label.split(' minus '); d=loss[a]-loss[b]; dr=[d[masks[r]].mean() for r in runs]; v=sorted(sum(t)/3 for t in itertools.product(dr,repeat=3))
    assert abs(d.mean()-c['pooled'])<1e-12 and abs(d[ds].mean()-c['disjoint'])<1e-12
    assert all(abs(dr[i]-c['run_deltas'][r])<1e-12 for i,r in enumerate(runs))
    assert np.allclose([v[0],v[-1]],c['bootstrap_exact_discrete_95_descriptive'],atol=1e-12)
for r in test:
    assert r['outside_train_support']==[i for i,(lo,hi) in enumerate(zip(x.min(axis=0),x.max(axis=0))) if not lo<=r['x'][i]<=hi]
print(json.dumps(dict(train=len(train),test=len(test),disjoint=int(ds.sum()),max_replay_error=max(errors.values()),max_independent_refit_error=max(optimal_errors.values()),max_gradient=max(gradients.values()),all_metrics_and_contrasts_recomputed=True,support_violations={r:int(sum(bool(t['outside_train_support']) for t in test if t['run']==r)) for r in runs},log_loss=j['test'],contrasts=j['contrasts']),sort_keys=True,indent=2))
