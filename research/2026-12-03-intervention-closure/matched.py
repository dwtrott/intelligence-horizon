import json,zipfile,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
p=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'
with zipfile.ZipFile(p) as z: rows=json.loads(z.read('controlled.json'))['train']
assert len(rows)==352
strata=defaultdict(list)
for i,r in enumerate(rows):
    assert max(r['history'])==r['origin']<r['destination']
    strata[(r['run'][0],r['run'][1],r['size'],r['run'][3],r['origin'],r['destination'])].append(i)
keep=sorted(i for ids in strata.values() if len(ids)>1 for i in ids)
state=np.array([r['history_values'][-1][2:] for r in rows]); contrasts=[]; ranks=[]
for ids in strata.values():
    assert len({tuple(rows[i]['run']) for i in ids})==len(ids)
    if len(ids)>1:
        v=state[ids]-state[ids].mean(0); contrasts.extend(v); ranks.append(int(np.linalg.matrix_rank(v,tol=1e-10)))
sv=np.linalg.svd(contrasts,compute_uv=False)
rows=[rows[i] for i in keep]; run=np.array(['|'.join(r['run']) for r in rows]); group=np.array(['|'.join(r['run'][:2]) for r in rows]); c=np.array([r['controls']+[r['horizon']/10] for r in rows]); pre=np.array([r['velocity'][-6:] for r in rows]); y=np.array([r['y'] for r in rows]); cur=np.array([r['persistence'] for r in rows]); hist=np.array([r['mean'] for r in rows]);
def weights(t):
    cnt=Counter(run[t]); return np.array([1/(len(cnt)*cnt[k]) for k in run[t]])
def std(a,t):
    s=a[t].std(0); return (a-a[t].mean(0))/np.where(s>1e-10,s,1)*(s>1e-10)
def designs(t):
    x=std(c,t); z=std(pre,t); b=np.column_stack([x]+[x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1])]); a=np.column_stack([b,z,z*z]); k=np.column_stack([a]+[z[:,i]*z[:,j] for i in range(6) for j in range(i+1,6) if i%3!=j%3]+[z[:,i]*x[:,6] for i in range(6)]); return [np.column_stack([np.ones(len(rows)),std(v,t)]) for v in (b,a,k)]
def fit(X,t,e,v):
    A=X[t]; B=X[e]; w=weights(t); reg=np.r_[0,np.full(A.shape[1]-1,.1)]; b=np.zeros(A.shape[1]); b[0]=np.log((w@v)/(1-w@v))
    def fg(b):
        z=A@b; return w@(np.logaddexp(0,z)-v*z)+.5*np.dot(reg,b*b),A.T@(w*(expit(z)-v))+reg*b
    sol=minimize(fg,b,jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':2000}); assert max(abs(fg(sol.x)[1]))<1e-7
    for _ in range(80):
        q=expit(A@b); g=fg(b)[1]
        if max(abs(g))<1e-12: break
        b-=np.linalg.solve(A.T@((w*q*(1-q))[:,None]*A)+np.diag(reg),g)
    assert max(abs(fg(b)[1]))<1e-10
    assert max(abs(expit(B@b)-expit(B@sol.x)),default=0)<1e-6
    return expit(B@b)
records=[]; folds={}
for g in sorted(set(group)):
    t=np.flatnonzero(group!=g); e=np.flatnonzero(group==g)
    preds={'historical':hist[e],'persistence':cur[e]}; preds.update({k:fit(a,t,e,y[t]) for k,a in zip(('null','additive','interactions'),designs(t))})
    th=float(np.quantile(y[t],.9,method='higher')); rt=t[cur[t]<th]; re=e[cur[e]<th]; ev=(y[rt]>=th).astype(float); ep={}
    if len(set(ev))==2 and len(re):
        ep={'prevalence':np.full(len(re),(weights(rt)@ev*len(rt)+.5)/(len(rt)+1))}; ep.update({k:fit(a,rt,re,ev) for k,a in zip(('null','additive','interactions'),designs(rt))})
    folds[g]={'test':len(e),'threshold':th,'at_risk':len(re),'events':int(sum(y[re]>=th)),'event_fit_has_both_classes':len(set(ev))==2}
    for j,i in enumerate(e):
        a={'i':int(i),'run':run[i],'group':g,'origin':rows[i]['origin'],'y':float(y[i]),'pred':{k:float(v[j]) for k,v in preds.items()}}
        if i in re and ep:
            h=list(re).index(i); a['event']={'y':int(y[i]>=th),'pred':{k:float(v[h]) for k,v in ep.items()}}
        records.append(a)
def summarize(event):
    rr=[r for r in records if not event or 'event' in r]; ii=np.array([r['i'] for r in rr]); w=weights(ii); rr=[r['event'] if event else r for r in rr]; yy=np.array([r['y'] for r in rr]); losses={}; metrics={}
    for k in rr[0]['pred']:
        pp=np.clip([r['pred'][k] for r in rr],1e-8,1-1e-8); ll=-yy*np.log(pp)-(1-yy)*np.log1p(-pp); losses[k]=ll; metrics[k]=[float(w@ll),float(w@(pp*pp+yy*(1-2*pp))),float(w@(pp-yy))]
    rng=np.random.default_rng(20261203); gg=np.unique(group[ii]); counts=np.array([len(set(run[ii[group[ii]==g]])) for g in gg]); samples=rng.integers(len(gg),size=(20000,len(gg))); ds={}
    for a,b in [('null','additive'),('additive','interactions'),('null','interactions')]:
        d=losses[a]-losses[b]; v=np.array([np.average(d[group[ii]==g],weights=w[group[ii]==g]) for g in gg]); bs=(v[samples]*counts[samples]).sum(1)/counts[samples].sum(1); ds[a+'-'+b]=[float(w@d),*np.quantile(bs,[.025,.975]).tolist()]
    return {'n':len(rr),'runs':len(set(run[ii])),'groups':len(gg),'events':int(yy.sum()) if event else None,'metrics':metrics,'contrasts':ds}
s={'strata':dict(Counter(map(len,strata.values()))),'matched_origins':len(rows),'matched_runs':len(set(run)),'matched_groups':len(set(group)),'within_stratum_ranks':dict(Counter(ranks)),'pooled_singular_values':sv.tolist(),'folds':folds,'metric_order':['logloss','brier','bias'],'contrast_order':['improvement','lo','hi'],'accuracy':summarize(False),'events':summarize(True)}
(out/'summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n'); (out/'predictions.json').write_text(json.dumps(records,indent=2,sort_keys=True)+'\n'); print(json.dumps(s,sort_keys=True))
