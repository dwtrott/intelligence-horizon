"""Independent reconstruction from OLMo2 archived results; no upstream acquisition.
Usage: python verify.py results.json > verification.json
"""
import sys,json,hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import root
from pathlib import Path
p=Path(sys.argv[1]); r=json.loads(p.read_text()); panel={int(k):np.array(v) for k,v in r['panel'].items()}
tr,te=r['train'],r['test']; assert len(tr)==63 and len(te)==28
train_orig=[t for t in range(32000,236001,4000) if t!=224000]+list(range(260000,304001,4000))
test_orig=list(range(416000,456001,4000))+[464000,468000,472000]+list(range(496000,548001,4000))
assert [z['origin'] for z in tr]==train_orig and [z['origin'] for z in te]==test_orig
hist=lambda t:list(range(t-16000,t+1,4000))
assert not {s for t in train_orig for s in hist(t)+[t+16000]} & {s for t in test_orig for s in hist(t)+[t+16000]}
# Independent closed-form equally spaced weights; augmented least squares for smoothing.
def feature(t):
    z=np.stack([panel[s] for s in hist(t)])
    v=np.array([-2,-1,0,1,2])@z/10
    a=np.array([2,-1,-2,-1,2])@z/7
    x=np.arange(-4,1); A=np.column_stack([np.ones(5),x,x*x/2])
    W=np.linalg.lstsq(np.vstack([A,np.diag([0,np.sqrt(.1),1])]),np.vstack([z,np.zeros((3,5))]),rcond=None)[0]
    c=[z[-1,0],np.log1p(6*13e9*t*8388608),z[-1,1],z[:,1].mean(),v[0],a[0],v[1],a[1]]
    s=c+list(z[-1,2:]); vel=s+list(v[2:]); sl=c+list(W[0,2:]); sv=sl+list(W[1,2:])
    return dict(controls=c,static=s,velocity=vel,acceleration=vel+list(a[2:]),smooth_level=sl,smooth_velocity=sv,smooth_acceleration=sv+list(W[2,2:]),mean=z[:,1].mean(),persistence=z[-1,1],trend=z[-1,1]+4*v[1])
F={t:feature(t) for t in train_orig+test_orig}; fd=0
for row in tr+te:
    t=row['origin']; assert row['destination']==t+16000 and row['y']==panel[t+16000][1]
    for k,v in F[t].items(): fd=max(fd,float(np.max(np.abs(np.array(v)-row['features'][k]))))
assert fd<1e-12
Y=np.array([panel[t+16000][1] for t in train_orig]); y=np.array([panel[t+16000][1] for t in test_orig]); L={}; md=pd=gd=0; metrics={}
for k in F[train_orig[0]]:
    if k in ('mean','persistence','trend'): q=np.array([F[t][k] for t in test_orig])
    else:
        X=np.array([F[t][k] for t in train_orig]); Z=np.array([F[t][k] for t in test_orig]); mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
        X=np.column_stack([np.ones(len(X)),(X-mu)/sd]); Z=np.column_stack([np.ones(len(Z)),(Z-mu)/sd]); penalty=np.r_[0,np.full(X.shape[1]-1,.01)]
        fun=lambda b: X.T@(expit(X@b)-Y)/len(Y)+penalty*b
        sol=root(fun,np.zeros(X.shape[1]),tol=1e-10); g=np.linalg.norm(fun(sol.x)); assert g<1e-10; gd=max(gd,g); q=expit(Z@sol.x)
    q=np.clip(q,1e-8,1-1e-8); pd=max(pd,float(np.max(np.abs(q-r['predictions'][k])))); L[k]=-y*np.log(q)-(1-y)*np.log1p(-q)
    metrics[k]=dict(logloss=float(L[k].mean()),brier=float(np.mean(q*q+y*(1-2*q))),bias=float(np.mean(q-y)))
    md=max(md,max(abs(metrics[k][m]-r['metrics'][k][m]) for m in metrics[k]))
assert pd<1e-9 and md<1e-10
# Verify frozen bootstrap from reconstructed predictions; additionally preserve actual gaps
rng=np.random.default_rng(20261203); draw=(rng.integers(len(te)-8+1,size=(20000,4,1))+np.arange(8)).reshape(20000,32)[:,:len(te)]
segments=np.split(np.arange(len(te)),np.flatnonzero(np.diff(test_orig)!=4000)+1); contrasts={}; bd=0
for name,c in r['contrasts'].items():
    a,b=name.split(' - '); delta=L[a]-L[b]; iv=np.quantile(delta[draw].mean(1),[.025,.975]); bd=max(bd,float(np.max(np.abs(iv-c['block_interval']))),abs(float(delta.mean())-c['mean'])); contrasts[name]={'mean':float(delta.mean()),'frozen_interval':iv.tolist(),'gap_preserving':{}}
    for length in (4,8):
        # stratified circular blocks confined to contiguous segments, fixed segment weights
        rg=np.random.default_rng(20261203+length); ids=[]
        for s in segments:
            n=len(s); l=min(n,length); d=(rg.integers(n,size=(20000,int(np.ceil(n/l)),1))+np.arange(l))%n; ids.append(s[d.reshape(20000,-1)[:,:n]])
        dd=np.concatenate(ids,axis=1); contrasts[name]['gap_preserving'][str(length)]=np.quantile(delta[dd].mean(1),[.025,.975]).tolist()
assert bd<1e-10
print(json.dumps(dict(input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),max_feature_error=fd,max_prediction_error=pd,max_gradient=gd,max_metric_error=md,max_bootstrap_error=bd,metrics=metrics,contrasts=contrasts,segments=[len(s) for s in segments],panel_n=len(panel),train_target_range=[float(Y.min()),float(Y.max())],test_target_range=[float(y.min()),float(y.max())],panel_target_max=float(max(z[1] for z in panel.values())),test_target_mean=float(y.mean())),indent=2,sort_keys=True))
