"""Frozen exploratory shape specificity audit. Python + numpy; raw, prior results, output."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
H=40
paths=[Path(p) for p in sys.argv[1:3]]
hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
assert hashes==['13cc9fc7f5bc17fca75c2f182bd4e37c711ceec7d0cc64a6d2b0b1c3c81c353c','afa27b1828cfe00a6e99e2a148bbd5fb87ed10b24865fa2ef0526a9b1b6f6a41']
raw,prior=[json.loads(p.read_text()) for p in paths]; prior=prior['target_shape']
def deriv(p,t):
    ts=sorted(s for s in p if t-H<=s<=t); assert len(ts)>=5
    u=(np.array(ts)-t)/H; A=np.column_stack([np.ones(len(u)),u,u*u/2]); w=np.exp(u)
    return np.linalg.solve(A.T@(w[:,None]*A)+np.diag([0,.01,.01]),A.T@(w*np.array([p[s] for s in ts])))[1:]
def logit(y):
    y=np.clip(y,1e-4,1-1e-4); return np.log(y/(1-y))
def sig(z): return np.clip(1/(1+np.exp(-np.clip(z,-700,700))),1e-4,1-1e-4)
def ll(y,p): return -y*np.log(p)-(1-y)*np.log1p(-p)
err=0.; rows={}
for split in ['train','test']:
    rows[split]=[]
    for r in prior[split]:
        t=r['t']; d={k:{int(s):v for s,v in a.items()} for k,a in raw[r['run']].items()}; times=d['y'].keys()&d['x'].keys()
        y={s:d['y'][s] for s in times}; x={s:d['x'][s] for s in times}; q={s:v*v for s,v in y.items()}; g={s:2*y[s]-x[s]-q[s] for s in times}
        dy,dx,dq,dg=[deriv(p,t) for p in (y,x,q,g)]; err=max(err,float(np.max(np.abs(dg-(2*dy-dx-dq)))))
        for p,dp in zip((y,x,q,g),(dy,dx,dq,dg)): assert np.array_equal(dp,deriv({s:v for s,v in p.items() if s<=t},t))
        assert r['dest']==t+H and r['future']==y[t+H] and r['y']==y[t]
        base=[y[t],t/H,np.log1p(sum(d['tokens'][s] for s in range(1,t+1))),*dy]; f={'history':base,'step_compute':base[:3]}
        for name,series,ds in [('shape',[g],[dg]),('raw',[x],[dx]),('expanded',[x,q],[dx,dq]),('target_nonlinear',[q],[dq])]:
            f[name]=base+[p[t] for p in series]; f[name+'_velocity']=f[name]+[v[0] for v in ds]; f[name+'_curvature']=f[name+'_velocity']+[v[1] for v in ds]
        rows[split].append(dict(run=r['run'],t=t,dest=r['dest'],y=y[t],future=y[t+H],f=f))
assert err<1e-12
tr,te=rows['train'],rows['test']; assert (len(tr),len(te))==(33,69)
assert all(a['dest']<b['t']-H for a in tr for b in te if a['run']==b['run'])
keys=['persistence',*tr[0]['f']]
def predict(tr,te,k):
    cur=logit([r['y'] for r in te]); z=logit([r['future'] for r in tr])-logit([r['y'] for r in tr])
    if k=='persistence': return sig(cur)
    A=np.array([r['f'][k] for r in tr]); B=np.array([r['f'][k] for r in te]); m=A.mean(0); sd=A.std(0); sd[sd<1e-12]=1; A=(A-m)/sd; B=(B-m)/sd
    beta=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(z-z.mean())); return sig(cur+z.mean()+B@beta)
folds=[]
for r in tr:
    fit=[a for a in tr if a['dest']<r['t']-H]
    if r['t']>=120 and len(fit)>=8:
        folds.append(dict(origin=r['t'],n=len(fit),loss={k:float(ll(r['future'],predict(fit,[r],k))[0]) for k in keys}))
cv={k:float(np.mean([f['loss'][k] for f in folds])) for k in keys} if folds else {}; selected=min(cv,key=cv.get) if cv else None
pred={k:predict(tr,te,k) for k in keys}; y=np.array([r['future'] for r in te]); runs=sorted({r['run'] for r in te}); groups={run:np.array([i for i,r in enumerate(te) if r['run']==run]) for run in runs}
metrics={}; comparisons={}
for k,p in pred.items():
    per={}
    for run,ix in groups.items():
        a,b=y[ix],p[ix]; bins=[]
        for j in range(5):
            m=(b>=j/5)&(b<(j+1)/5); bins.append([int(m.sum()),float(b[m].mean()) if m.any() else None,float(a[m].mean()) if m.any() else None])
        per[run]=dict(log_loss=float(ll(a,b).mean()),squared_error=float(((a-b)**2).mean()),bias=float((b-a).mean()),calibration=bins)
    metrics[k]=dict(per_run=per,macro={m:float(np.mean([v[m] for v in per.values()])) for m in ('log_loss','squared_error','bias')})
for a,b in [('history','shape_velocity'),('step_compute','shape_velocity'),('persistence','shape_velocity'),('shape','shape_velocity'),('shape_velocity','shape_curvature'),('shape_velocity','expanded_velocity'),('shape_velocity','target_nonlinear_velocity'),('target_nonlinear','target_nonlinear_velocity'),('expanded','expanded_velocity')]+([('persistence',selected),('history',selected)] if selected else []):
    delta=ll(y,pred[a])-ll(y,pred[b]); per={}
    for run,ix in groups.items():
        keep=[]; last=-1
        for i in sorted(ix,key=lambda i:te[i]['t']):
            if te[i]['t']>=last: keep.append(i); last=te[i]['dest']
        per[run]=dict(delta=float(delta[ix].mean()),nonoverlap=float(delta[keep].mean()),n_nonoverlap=len(keep))
    comparisons[a+'->'+b]=dict(macro=float(np.mean([v['delta'] for v in per.values()])),nonoverlap_macro=float(np.mean([v['nonoverlap'] for v in per.values()])),run_range=[min(v['delta'] for v in per.values()),max(v['delta'] for v in per.values())],per_run=per)
out=dict(input_sha256=hashes,numpy=np.__version__,derivative_identity_max_error=err,cv=dict(folds=folds,mean_log_loss=cv,selected=selected),metrics=metrics,comparisons=comparisons,train=[[r['run'],r['t'],r['dest']] for r in tr],test=[[r['run'],r['t'],r['dest'],r['future']] for r in te],predictions={k:v.tolist() for k,v in pred.items()})
Path(sys.argv[3]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
