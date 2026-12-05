import collections, hashlib, json, sys, zipfile
import numpy as np
from scipy.special import expit
SHA='21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'
def weights(keys):
    c=collections.Counter(keys); return np.array([1/(len(c)*c[k]) for k in keys])
def group(r): return r['run'][0].split('-')[0].split('1.')[0]
def standard(x,w):
    mu=w@x; sd=np.sqrt(w@((x-mu)**2)); return mu,np.where(sd==0,1,sd)
def points(r):
    z=np.array(r['history_values']); t=np.array(r['history']); x=t*r['x']/r['origin']; a=np.column_stack([z[:,0],np.full(5,np.log(r['size'])),np.log1p(x)])
    assert np.all(np.diff(t)>0) and t[-1]==r['origin']<r['destination']
    return a,z[:,2:],(x-x[-1])/10

def transform(rows):
    d={}
    for r in rows:
        a,z,x=points(r)
        for i,t in enumerate(r['history']):
            k=(tuple(r['run']),t); v=np.r_[a[i],z[i]]
            if k in d: np.testing.assert_allclose(d[k],v,rtol=1e-12,atol=1e-12)
            d[k]=v
    q=np.array(list(d.values())); w=weights([k[0] for k in d]); am,asd=standard(q[:,:3],w); zm,zsd=standard(q[:,3:],w)
    A=np.c_[np.ones(len(q)),(q[:,:3]-am)/asd]; Z=(q[:,3:]-zm)/zsd
    B=np.linalg.solve(A.T@(w[:,None]*A)+np.diag([0,.01,.01,.01]),A.T@(w[:,None]*Z)); R=Z-A@B; eig,U=np.linalg.eigh(R.T@(w[:,None]*R)); u=U[:,-1]; u*=1 if u.sum()>0 or (u.sum()==0 and u[np.argmax(abs(u))]>0) else -1
    def feat(r):
        a,z,x=points(r); f=((z-zm)/zsd-np.c_[np.ones(5),(a-am)/asd]@B)@u
        v=(x-x.mean())/sum((x-x.mean())**2); ac=np.linalg.pinv(np.c_[np.ones(5),x,x*x/2])[2]
        np.testing.assert_allclose([v.sum(),v@x,ac.sum(),ac@x,ac@(x*x/2)],[0,1,0,0,1],atol=1e-10)
        c=r['controls']+[float(f[-1])]; return {'factor_level':c,'factor_velocity':c+[float(v@f)],'factor_acceleration':c+[float(v@f),float(ac@f)]}
    return feat,{'checkpoints':len(d),'loadings':u.tolist(),'explained':float(eig[-1]/sum(eig))}

def fit(X,Z,y,w):
    mu=X.mean(0); sd=X.std(0); sd[sd==0]=1; X=np.c_[np.ones(len(X)),(X-mu)/sd]; Z=np.c_[np.ones(len(Z)),(Z-mu)/sd]; b=np.zeros(X.shape[1]); R=np.diag([0]+[.01]*(len(b)-1))
    for i in range(100):
        p=expit(X@b); g=X.T@(w*(p-y))+R@b
        if np.linalg.norm(g)<1e-12: break
        b-=np.linalg.solve(X.T@((w*p*(1-p))[:,None]*X)+R,g)
    else: raise RuntimeError('nonconvergence')
    return np.clip(expit(Z@b),1e-8,1-1e-8)

def main():
    path=sys.argv[1]; assert hashlib.sha256(open(path,'rb').read()).hexdigest()==SHA
    with zipfile.ZipFile(path) as z: rows=json.loads(z.read('controlled.json'))['train']
    groups=np.array([group(r) for r in rows]); assert set(groups)=={'C4','Dolma','DCLM'}
    keys=[tuple(r['run']) for r in rows]; assert len(rows)==352 and len(set(keys))==29
    models=['controls','static','velocity','acceleration','factor_level','factor_velocity','factor_acceleration','mean','persistence']; P={m:np.zeros(len(rows)) for m in models}; y=np.array([r['y'] for r in rows]); folds={}
    for g in sorted(set(groups)):
        a=np.where(groups!=g)[0]; b=np.where(groups==g)[0]; tr=[rows[i] for i in a]; te=[rows[i] for i in b]; assert not set(keys[i] for i in a)&set(keys[i] for i in b)
        F,meta=transform(tr); X=[r|F(r) for r in tr]; Z=[r|F(r) for r in te]; w=weights([keys[i] for i in a]); folds[g]=meta|{'fit_origins':len(a),'test_origins':len(b),'test_runs':len(set(keys[i] for i in b))}
        for r in te:
            altered=dict(r,y=-99,destination=r['destination']+1); assert F(r)==F(altered)
        for m in models:
            P[m][b]=np.clip([r[m] for r in te],1e-8,1-1e-8) if m in ['mean','persistence'] else fit(np.array([r[m] for r in X]),np.array([r[m] for r in Z]),y[a],w)
    L={m:-(y*np.log(p)+(1-y)*np.log1p(-p)) for m,p in P.items()}; w=weights(keys)
    def metrics(idx):
        wt=weights([keys[i] for i in idx]); return {m:{'logloss':float(wt@L[m][idx]),'brier':float(wt@(y[idx]*(1-p[idx])**2+(1-y[idx])*p[idx]**2)),'bias':float(wt@(p[idx]-y[idx]))} for m,p in P.items()}
    runs=sorted(set(keys)); masks=[np.array([k==r for k in keys]) for r in runs]; rng=np.random.default_rng(20261203); draws=rng.integers(len(runs),size=(20000,len(runs))); contrasts={}
    for a,b in [('controls','factor_level'),('factor_level','factor_velocity'),('factor_velocity','factor_acceleration'),('controls','factor_acceleration'),('static','velocity'),('velocity','acceleration'),('mean','factor_acceleration')]:
        v=np.array([(L[a]-L[b])[m].mean() for m in masks]); contrasts[a+' - '+b]={'mean':float(v.mean()),'interval':np.quantile(v[draws].mean(1),[.025,.975]).tolist(),'positive_runs':int(sum(v>0)),'per_group':{g:float(weights([keys[i] for i in np.where(groups==g)[0]])@(L[a]-L[b])[groups==g]) for g in folds}}
    print(json.dumps({'sha256':SHA,'folds':folds,'metrics':metrics(np.arange(len(rows))),'by_group':{g:metrics(np.where(groups==g)[0]) for g in folds},'contrasts':contrasts,'predictions':{m:p.tolist() for m,p in P.items()}},sort_keys=True,indent=2))
if __name__=='__main__':main()
