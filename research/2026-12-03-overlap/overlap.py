import json, zipfile, hashlib, sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.optimize import minimize

p=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'
with zipfile.ZipFile(p) as z: rows=json.loads(z.read('controlled.json'))['train']
assert len(rows)==352
runs=np.array(['|'.join(r['run']) for r in rows]); sizes=np.array([r['run'][1] for r in rows]); groups=np.array([r['run'][0].split('-')[0] if r['run'][0].startswith('DCLM') else ('Dolma' if r['run'][0].startswith('Dolma') else 'C4') for r in rows]); assert set(groups)=={'DCLM','Dolma','C4'}
c=np.array([r['controls']+[r['horizon']/10] for r in rows]); pre=np.array([r['velocity'][-6:] for r in rows]); y=np.array([r['y'] for r in rows]); current=np.array([r['persistence'] for r in rows]); hist=np.array([r['mean'] for r in rows]); assert all(max(r['history'])==r['origin']<r['destination'] for r in rows)
def wt(idx):
    n=Counter(runs[idx]); return np.array([1/(len(n)*n[r]) for r in runs[idx]])
def standard(a,t):
    s=a[t].std(0); return (a-a[t].mean(0))/np.where(s>1e-10,s,1)*(s>1e-10)
def designs(t):
    x=standard(c,t); z=standard(pre,t); base=np.column_stack([x]+[x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1])]); add=np.column_stack([base,z,z*z]); cross=np.column_stack([add]+[z[:,i]*z[:,j] for i in range(6) for j in range(i+1,6) if i%3!=j%3]+[z[:,i]*x[:,6] for i in range(6)]); return [np.column_stack([np.ones(len(rows)),standard(v,t)]) for v in (base,add,cross)]
def fit(X,t,e,v):
    w=wt(t); A=X[t]; B=X[e]; reg=np.r_[0,np.full(A.shape[1]-1,.1)]; b=np.zeros(A.shape[1]); b[0]=np.log((w@v)/(1-w@v))
    def fg(b):
        z=A@b; return w@(np.logaddexp(0,z)-v*z)+.5*np.dot(reg,b*b),A.T@(w*(expit(z)-v))+reg*b
    sol=minimize(fg,b,jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':2000}); assert max(abs(fg(sol.x)[1]))<1e-7
    for _ in range(50):
        q=expit(A@b); g=fg(b)[1]
        if max(abs(g))<1e-12: break
        b-=np.linalg.solve(A.T@((w*q*(1-q))[:,None]*A)+np.diag(reg),g)
    assert max(abs(fg(b)[1]))<1e-10
    assert max(abs(expit(B@b)-expit(B@sol.x)),default=0)<1e-6
    return expit(B@b)
records=[]; folds={}
for g in sorted(set(groups)):
    t=np.flatnonzero(groups!=g); e=np.flatnonzero(groups==g); x=standard(c,t); rank=sum(c[t].std(0)>1e-10); d=cdist(x,x)/np.sqrt(rank); same=sizes[:,None]==sizes; other=runs[:,None]!=runs; ref=np.min(np.where((same&other)[np.ix_(t,t)],d[np.ix_(t,t)],np.inf),axis=1); cutoff=float(np.quantile(ref[np.isfinite(ref)],.95)); nearest=np.min(np.where(same[np.ix_(e,t)],d[np.ix_(e,t)],np.inf),axis=1); timeok=np.array([any(sizes[j]==sizes[i] for j in t) and min(c[t[sizes[t]==sizes[i]],3])<=c[i,3]<=max(c[t[sizes[t]==sizes[i]],3]) for i in e]); supported=(nearest<=cutoff)&timeok
    X=designs(t); preds={'historical':hist[e],'persistence':current[e]}; preds.update({k:fit(a,t,e,y[t]) for k,a in zip(('null','additive','interactions'),X)})
    threshold=float(np.quantile(y[t],.9,method='higher')); rt=t[current[t]<threshold]; re=e[current[e]<threshold]; ev=(y[rt]>=threshold).astype(float); ep={};
    if len(set(ev))==2:
        ep={'prevalence':np.full(len(re),(wt(rt)@ev*len(rt)+.5)/(len(rt)+1)),'historical':np.array([(sum(v[1]>=threshold for v in rows[i]['history_values'])+.5)/6 for i in re])}; ep.update({k:fit(a,rt,re,ev) for k,a in zip(('null','additive','interactions'),designs(rt))})
    folds[g]={'fit':len(t),'test':len(e),'support':int(supported.sum()),'cutoff':cutoff,'time_ok':int(timeok.sum()),'threshold':threshold,'train_at_risk':len(rt),'train_events':int(ev.sum()),'test_at_risk':len(re),'test_events':int(sum(y[re]>=threshold))}
    for j,i in enumerate(e):
        a={'index':int(i),'run':runs[i],'group':g,'size':sizes[i],'origin':rows[i]['origin'],'support':bool(supported[j]),'distance':float(nearest[j]) if np.isfinite(nearest[j]) else None,'y':float(y[i]),'pred':{k:float(v[j]) for k,v in preds.items()}}
        if i in re and ep:
            h=list(re).index(i); a['event']={'y':int(y[i]>=threshold),'pred':{k:float(v[h]) for k,v in ep.items()}}
        records.append(a)
def summarize(rs,event=False):
    if event: rs=[r for r in rs if 'event' in r]
    if not rs:return None
    ids=np.array([r['index'] for r in rs]); w=wt(ids); yy=np.array([(r['event'] if event else r)['y'] for r in rs]); keys=list((rs[0]['event'] if event else rs[0])['pred']); losses={}; metrics={}
    for k in keys:
        pp=np.clip([(r['event'] if event else r)['pred'][k] for r in rs],1e-8,1-1e-8); ll=-yy*np.log(pp)-(1-yy)*np.log1p(-pp); losses[k]=ll; metrics[k]=[float(w@ll),float(w@(pp*pp+yy*(1-2*pp))),float(w@(pp-yy))]
    ur=np.unique(runs[ids]); rng=np.random.default_rng(20261203); contrasts={}
    for a,b in [('null','additive'),('additive','interactions'),('historical','interactions')]:
        delta=losses[a]-losses[b]; v=np.array([delta[runs[ids]==r].mean() for r in ur]); bs=v[rng.integers(len(v),size=(20000,len(v)))].mean(1); contrasts[a+'-'+b]=[float(w@delta),*np.quantile(bs,[.025,.975]).tolist()]
    return {'n':len(rs),'runs':len(ur),'mean':float(w@yy),'events':int(yy.sum()) if event else None,'metrics':metrics,'contrasts':contrasts}
summary={'folds':folds,'metrics_order':['logloss','brier','bias'],'contrast_order':['delta','lower','upper'],'supported':{k:summarize([r for r in records if r['support']],k=='event') for k in ('accuracy','event')},'unrestricted':{k:summarize(records,k=='event') for k in ('accuracy','event')},'by_size':{s:summarize([r for r in records if r['support'] and r['size']==s]) for s in sorted(set(sizes))}}
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n'); (out/'predictions.json').write_text(json.dumps(records,indent=2,sort_keys=True)+'\n'); print(json.dumps(summary,sort_keys=True))
