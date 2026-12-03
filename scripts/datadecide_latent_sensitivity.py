"""Retrospective causal latent precursor diagnostic; see frozen protocol 94f28c0."""
import collections, hashlib, itertools, json, sys, zipfile
import numpy as np
from scipy.special import expit

GRID = [0,.01,.1,1,10,100,1000]
SHA = '21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'

def weights(rows):
    c=collections.Counter(tuple(r['run']) for r in rows)
    return np.array([1/(len(c)*c[tuple(r['run'])]) for r in rows])

def coords(r):
    x=(np.array(r['history'])-r['origin'])*r['x']/r['origin']/10
    assert len(x)==5 and np.all(np.diff(x)>0) and x[-1]==0 and r['destination']>r['origin']
    return x

def basis(x):
    return np.stack([np.ones_like(x),x,x*x/2],axis=-1)

def curve(x,y,pair):
    X=basis(x)
    return np.linalg.solve(X.T@X+np.diag([0,*pair]),X.T@y)

def prefix(r,j,pair):
    x=coords(r); z=np.asarray(r['history_values'])[:,j+2]; x=x-x[3]
    return float(basis(x[4])@curve(x[:4],z[:4],pair))

def tune(rows):
    w=weights(rows); y=np.array([r['history_values'][-1][2:] for r in rows]); out=[]
    for j in range(3):
        candidates=[]
        for pair in itertools.product(GRID,repeat=2):
            pred=np.array([prefix(r,j,pair) for r in rows]); candidates.append((float(w@((pred-y[:,j])**2)),pair))
        mse,pair=min(candidates); out.append({'pair':pair,'mse':mse,'unpenalized_mse':next(m for m,p in candidates if p==(0,0)),'grid':candidates})
    return out

def features(r,tuning):
    z=np.asarray(r['history_values']); x=coords(r)
    b=np.array([curve(x,z[:,j+2],t['pair']) for j,t in enumerate(tuning)])
    c=list(r['controls']); level=c+b[:,0].tolist(); vel=level+b[:,1].tolist()
    return {k:r[k] for k in ['controls','static','velocity','acceleration']}|{'latent_level':level,'latent_velocity':vel,'latent_acceleration':vel+b[:,2].tolist()}

def fit(X,Z,y,w):
    mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
    X=np.column_stack([np.ones(len(X)),(X-mu)/sd]); Z=np.column_stack([np.ones(len(Z)),(Z-mu)/sd]); b=np.zeros(X.shape[1]); R=np.diag([0]+[.01]*(len(b)-1))
    for i in range(100):
        p=expit(X@b); g=X.T@(w*(p-y))+R@b
        if np.linalg.norm(g)<1e-12: break
        H=X.T@((w*p*(1-p))[:,None]*X)+R; b-=np.linalg.solve(H,g)
    else: raise RuntimeError('fit failed')
    return np.clip(expit(Z@b),1e-8,1-1e-8),{'gradient':float(np.linalg.norm(g)),'iterations':i,'coef':b.tolist(),'mean':mu.tolist(),'sd':sd.tolist()}

def evaluate(train,test,original):
    tuning=tune(train); tr=[features(r,tuning) for r in train]; te=[features(r,tuning) for r in test]; w=weights(train); wt=weights(test)
    y=np.array([r['y'] for r in train]); yy=np.array([r['y'] for r in test]); predictions={}; fits={}
    for k in tr[0]:
        predictions[k],fits[k]=fit(np.array([r[k] for r in tr]),np.array([r[k] for r in te]),y,w)
    for k in ['mean','persistence']: predictions[k]=np.array(original['predictions'][k])
    loss={k:-(yy*np.log(p)+(1-yy)*np.log1p(-p)) for k,p in predictions.items()}
    metrics={k:{'logloss':float(wt@loss[k]),'brier':float(wt@(yy*(1-p)**2+(1-yy)*p*p)),'bias':float(wt@(p-yy))} for k,p in predictions.items()}
    raw_error=max(abs(metrics[k]['logloss']-original['metrics'][k]['logloss']) for k in ['controls','static','velocity','acceleration','mean','persistence']); assert raw_error<1e-7
    # Future perturbation of the fifth measurement cannot affect the four-point prediction.
    for r in train+test:
        changed=dict(r,history_values=[list(a) for a in r['history_values']]); changed['history_values'][-1][2:]=[10,20,30]
        for j,t in enumerate(tuning): assert prefix(r,j,t['pair'])==prefix(changed,j,t['pair'])
    runs=sorted(set(tuple(r['run']) for r in test)); ids=[np.array([tuple(r['run'])==u for r in test]) for u in runs]
    broad=[u[0].split('-')[0] for u in runs]; groups=sorted(set(broad)); rng=np.random.default_rng(20261203)
    rb=rng.integers(len(runs),size=(20000,len(runs))); cb=rng.integers(len(groups),size=(20000,len(groups)))
    contrasts={}
    for a,b in [('controls','latent_level'),('latent_level','latent_velocity'),('latent_velocity','latent_acceleration'),('controls','latent_acceleration'),('mean','latent_acceleration'),('acceleration','latent_acceleration')]:
        delta=np.array([(loss[a]-loss[b])[m].mean() for m in ids]); gd=np.array([delta[np.array(broad)==g].mean() for g in groups]); n=np.array([broad.count(g) for g in groups]); cdraw=(gd[cb]*n[cb]).sum(1)/n[cb].sum(1)
        loo=(delta.sum()-delta)/(len(delta)-1)
        contrasts[a+' minus '+b]={'mean':float(delta.mean()),'run_interval':np.quantile(delta[rb].mean(1),[.025,.975]).tolist(),'corpus_interval':np.quantile(cdraw,[.025,.975]).tolist(),'positive_runs':int(sum(delta>0)),'leave_one_run_range':[float(min(loo)),float(max(loo))],'by_run':[[list(u),float(v)] for u,v in zip(runs,delta)]}
    return {'tuning':tuning,'metrics':metrics,'contrasts':contrasts,'fits':fits,'predictions':{k:p.tolist() for k,p in predictions.items()},'raw_logloss_max_error':raw_error,'prefix_checks':3*(len(train)+len(test))}

def main():
    raw=open(sys.argv[1],'rb').read(); assert hashlib.sha256(raw).hexdigest()==SHA
    with zipfile.ZipFile(sys.argv[1]) as z: d=json.loads(z.read('controlled.json'))
    tr,te=d['train'],d['test']; out={'input_sha256':SHA,'main':evaluate(tr,te,d),'unseen_size':{}}
    for s,r in d['unseen_size'].items():out['unseen_size'][s]=evaluate([x for x in tr if x['run'][1]!=s],[te[i] for i in r['test_indices']],r['result'])
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':main()
