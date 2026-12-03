#!/usr/bin/env python3
"""Exploratory matched-offset analysis of archived Open-Sci math forecasts."""
import hashlib,json,pathlib,sys
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

def weights(rr):
    c=Counter(r['run'] for r in rr)
    return np.array([1/(len(c)*c[r['run']]) for r in rr])
def ll(y,p):
    p=np.clip(p,1e-6,1-1e-6); return -y*np.log(p)-(1-y)*np.log1p(-p)
def hist(r): return np.mean(r['target_history'])
def design(rr,n): return np.array([[hist(r),*r['x'][:n]] for r in rr])
def main(src,dst):
    raw=pathlib.Path(src).read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    assert digest=='74fbe1ac53fe19e37a30e49b6121c01ea230d0359350130881f0cec3e03761f4'
    d=json.loads(raw);tr,te=d['training'],d['forecasts']; assert len(tr)==227 and len(te)==255
    for r in tr+te:
        assert len(r['history'])==len(r['target_history'])==5 and max(r['history'])==r['origin']<r['destination']
        assert r['p']==r['target_history'][-1]
    assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te)
    fits={}; maxgrad=0.; maxdiff=0.
    names={'offset_loss_compute':5,'offset_history':8,'offset_static':9,'offset_velocity':10,'offset_acceleration':11}
    for r in te: r['new']={'mean5':float(hist(r)),'persistence':r['p']}
    for s,c in sorted({(r['size'],r['corpus']) for r in te}):
        t=[r for r in tr if r['size']!=s and r['corpus']!=c];e=[r for r in te if r['size']==s and r['corpus']==c];w=weights(t)*len(t);y=np.array([r['y'] for r in t]);a=logit(np.clip([hist(r) for r in t],1e-6,1-1e-6));b=logit(np.clip([hist(r) for r in e],1e-6,1-1e-6));fits[s+'/'+c]={}
        for name,n in names.items():
            X,Z=design(t,n),design(e,n);mu=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));act=sd>1e-10
            def prep(v):return np.c_[np.ones(len(v)),np.where(act,(v-mu)/np.where(act,sd,1),0.)]
            X,Z=prep(X),prep(Z);pen=np.r_[0.,np.ones(n+1)]
            def fun(beta):
                z=X@beta+a;return np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.sum(pen*beta**2)
            def grad(beta):return X.T@(w*(expit(X@beta+a)-y))+pen*beta
            def hess(beta):
                p=expit(X@beta+a);return X.T@((w*p*(1-p))[:,None]*X)+np.diag(pen)
            opt=minimize(fun,np.zeros(n+2),jac=grad,method='BFGS',options={'gtol':1e-9,'maxiter':500}); g=np.max(abs(grad(opt.x)));assert g<2e-6
            alt=minimize(fun,np.zeros(n+2),jac=grad,hess=hess,method='trust-exact',options={'gtol':1e-9,'maxiter':500});assert np.max(abs(grad(alt.x)))<2e-6
            p=expit(Z@opt.x+b);diff=np.max(abs(p-expit(Z@alt.x+b)));assert diff<2e-6
            maxgrad=max(maxgrad,float(g));maxdiff=max(maxdiff,float(diff));fits[s+'/'+c][name]={'beta':opt.x.tolist(),'mean':mu.tolist(),'sd':sd.tolist(),'active':act.tolist(),'n_train':len(t),'n_test':len(e)}
            for r,v in zip(e,p):r['new'][name]=float(v)
    groups={'all':te,**{k:[r for r in te if r['phase']=='test_'+k] for k in ['constant','cooldown']},**{s:[r for r in te if r['size']==s] for s in sorted({r['size'] for r in te})}}
    out={}
    pairs=[('mean5','offset_acceleration'),('offset_history','offset_static'),('offset_static','offset_velocity'),('offset_velocity','offset_acceleration'),('mean5','offset_history')]
    for g,rr in groups.items():
        w=weights(rr);y=np.array([r['y'] for r in rr]);m={};l={}
        for k in rr[0]['new']:
            p=np.array([r['new'][k] for r in rr]);l[k]=ll(y,p);ece=sum(abs(float(w[z]@(p[z]-y[z]))) for j in range(10) for z in [(p>=j/10)&(p<(j+1)/10 if j<9 else p<=1)])
            m[k]={'log_loss':float(w@l[k]),'squared_score_error':float(w@((p-y)**2)),'bias':float(w@(p-y)),'ece10':ece}
        contrasts={}
        for a,b in pairs:
            delta=l[a]-l[b];v={'improvement':float(w@delta)}
            for cluster in ['size','corpus']:
                keys=sorted({r[cluster] for r in rr});cs=[]
                for key in keys:
                    ids=[i for i,r in enumerate(rr) if r[cluster]==key];cs.append(float(weights([rr[i] for i in ids])@delta[ids]))
                if len(cs)>1:
                    rng=np.random.default_rng(20261202);sample=np.array(cs)[rng.integers(0,len(cs),(5000,len(cs)))].mean(axis=1);v[cluster+'_descriptive_95']=np.quantile(sample,[.025,.975]).tolist()
            contrasts[a+' minus '+b]=v
        out[g]={'n':len(rr),'metrics':m,'contrasts':contrasts}
    result={'input_sha256':digest,'n_fits':sum(map(len,fits.values())),'max_gradient':maxgrad,'max_independent_optimizer_prediction_difference':maxdiff,'groups':out,'fits':fits,'predictions':[{k:r[k] for k in ['run','size','corpus','origin','destination','history','phase','y','new']} for r in te]}
    pathlib.Path(dst).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
