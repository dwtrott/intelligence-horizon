import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
H=['859eb93c6592bfd7547cbc06382c802ab403738184558f7e9860d1e7ecb52103','74fbe1ac53fe19e37a30e49b6121c01ea230d0359350130881f0cec3e03761f4']
def key(r): return (r['run'],tuple(r['history']),r['origin'],r['destination'])
def weights(rs):
    c=Counter(r['run'] for r in rs); return np.array([1/(len(c)*c[r['run']]) for r in rs])
def main(a,b,out):
    ds=[]
    for path,h in zip([a,b],H):
        raw=Path(path).read_bytes(); assert hashlib.sha256(raw).hexdigest()==h; ds.append(json.loads(raw))
    parts=[]; dg=0.
    for part,n in [('training',118),('forecasts',156)]:
        aa,bb=[d[part] for d in ds]; other={key(r):r for r in aa}; lookup={(r['run'],r['origin']):r['x'][0] for r in aa}; rr=[]
        assert len(other)==len(lookup)==len(bb)==len({key(r) for r in bb})
        for r in bb:
            z=other[key(r)]; assert z['x'][:5]==r['x'][:5] and z['geometry']==r['geometry'] and max(r['history'])==r['origin']<r['destination']
            if not all((r['run'],t) in lookup for t in r['history']): continue
            t=(np.array(r['history'])-r['origin'])/24e9; X=np.c_[np.ones(5),t,t*t/2]; W=np.linalg.pinv(X)[1:]; v=np.array([lookup[r['run'],i] for i in r['history']]); d=W@v; dg=max(dg,float(np.max(abs(d-np.linalg.lstsq(X,v,rcond=None)[0][1:])))); assert np.allclose(W@W.T,z['geometry'])
            m=float(np.mean(r['target_history'])); rr.append(dict(r,mean5=m,base=[m]+r['x'][:8],prec=z['x'][8:11],ld=d.tolist(),preds={'mean5':m,'persistence':r['p']}))
        assert len(rr)==n; parts.append(rr)
    tr,te=parts; assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te) and {r['phase'] for r in te}=={'test_cooldown'}
    specs={('lossdyn_' if ld else '')+name:(ld,n) for ld in [False,True] for n,name in enumerate(['history','static','velocity','acceleration'])}
    def design(rs,ld,n): return np.array([r['base']+(r['ld'] if ld else [])+r['prec'][:n] for r in rs])
    fits={}; gap=0.; gm=0.
    for size,corpus in sorted({(r['size'],r['corpus']) for r in te}):
        t=[r for r in tr if r['size']!=size and r['corpus']!=corpus]; e=[r for r in te if r['size']==size and r['corpus']==corpus]; w=weights(t)*len(t); y=np.array([r['y'] for r in t]); fits[size+'/'+corpus]={}
        a=logit(np.clip([r['mean5'] for r in t],1e-6,1-1e-6)); b=logit(np.clip([r['mean5'] for r in e],1e-6,1-1e-6))
        for name,(ld,n) in specs.items():
            X,Z=design(t,ld,n),design(e,ld,n); mu=np.average(X,axis=0,weights=w); sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w)); active=sd>1e-10
            def prep(v): return np.c_[np.ones(len(v)),np.where(active,(v-mu)/np.where(active,sd,1),0.)]
            X,Z=prep(X),prep(Z); pen=np.r_[0.,np.ones(X.shape[1]-1)]
            def f(beta):
                z=X@beta+a; return np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.sum(pen*beta**2)
            def g(beta): return X.T@(w*(expit(X@beta+a)-y))+pen*beta
            def h(beta):
                p=expit(X@beta+a); return X.T@((w*p*(1-p))[:,None]*X)+np.diag(pen)
            u=minimize(f,np.zeros(X.shape[1]),jac=g,method='BFGS',options={'gtol':1e-9}); v=minimize(f,np.zeros(X.shape[1]),jac=g,hess=h,method='trust-exact',options={'gtol':1e-9}); p=expit(Z@u.x+b); gap=max(gap,float(np.max(abs(p-expit(Z@v.x+b))))); gm=max(gm,float(np.max(abs(g(u.x)))),float(np.max(abs(g(v.x))))); assert gap<2e-6 and gm<2e-6
            fits[size+'/'+corpus][name]=dict(beta=u.x.tolist(),mean=mu.tolist(),sd=sd.tolist(),active=active.tolist(),n_train=len(t),n_test=len(e))
            for r,q in zip(e,p): r['preds'][name]=float(q)
    groups={'all':te,**{s:[r for r in te if r['size']==s] for s in sorted({r['size'] for r in te})}}; results={}
    pairs=[('history','lossdyn_history'),('static','velocity'),('velocity','acceleration'),('lossdyn_static','lossdyn_velocity'),('lossdyn_velocity','lossdyn_acceleration'),('acceleration','lossdyn_acceleration'),('mean5','lossdyn_acceleration'),('lossdyn_history','lossdyn_acceleration')]
    for group,rs in groups.items():
        w=weights(rs); y=np.array([r['y'] for r in rs]); metrics={}; losses={}
        for name in rs[0]['preds']:
            p=np.clip([r['preds'][name] for r in rs],1e-6,1-1e-6); losses[name]=-y*np.log(p)-(1-y)*np.log1p(-p); metrics[name]=dict(log_loss=float(w@losses[name]),brier=float(w@(y*(1-p)**2+(1-y)*p**2)),squared_error=float(w@((p-y)**2)),bias=float(w@(p-y)),ece10=sum(abs(float(w[z]@(p[z]-y[z]))) for i in range(10) for z in [(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)]))
        contrasts={}
        for u,v in pairs:
            d=losses[u]-losses[v]; c={'improvement':float(w@d)}
            for cluster in ['size','corpus']:
                vals=[]
                for k in sorted({r[cluster] for r in rs}):
                    ii=[i for i,r in enumerate(rs) if r[cluster]==k]; vals.append(float(weights([rs[i] for i in ii])@d[ii]))
                if len(vals)>1:
                    rng=np.random.default_rng(20261202); x=np.array(vals)[rng.integers(len(vals),size=(5000,len(vals)))].mean(axis=1); c[cluster+'_descriptive_95']=np.quantile(x,[.025,.975]).tolist()
            contrasts[u+' minus '+v]=c
        results[group]=dict(n=len(rs),metrics=metrics,contrasts=contrasts)
    Path(out).write_text(json.dumps(dict(input_sha256=H,n_train=len(tr),n_test=len(te),n_fits=sum(map(len,fits.values())),max_derivative_gap=dg,max_optimizer_gap=gap,max_gradient=gm,groups=results,fits=fits,forecasts=[{k:r[k] for k in ['run','size','corpus','history','origin','destination','y','ld','preds']} for r in te]),sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
