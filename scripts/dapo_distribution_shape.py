"""Replay frozen DAPO target_shape rows; exploratory distribution-shape audit."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
raw_bytes=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw_bytes).hexdigest()=='13cc9fc7f5bc17fca75c2f182bd4e37c711ceec7d0cc64a6d2b0b1c3c81c353c'
raw=json.loads(raw_bytes); old=json.loads(Path(sys.argv[2]).read_text())['target_shape']; h=40

def deriv(p,t):
    ts=sorted(s for s in p if t-h<=s<=t); assert len(ts)>=5
    u=(np.array(ts)-t)/h; A=np.column_stack([np.ones(len(u)),u,u*u/2]); w=np.exp(u)
    return np.linalg.solve(A.T@(w[:,None]*A)+np.diag([0,.01,.01]),A.T@(w*np.array([p[s] for s in ts])))[1:]

def logit(y):
    p=np.clip(y,1e-4,1-1e-4); return np.log(p/(1-p))
def sigmoid(z): return np.clip(1/(1+np.exp(-np.clip(z,-700,700))),1e-4,1-1e-4)
def loss(y,p): return -y*np.log(p)-(1-y)*np.log1p(-p)
rows=[]; diagnostics={}
for run in sorted({r['run'] for s in ['train','test'] for r in old[s]}):
    d={k:{int(t):v for t,v in a.items()} for k,a in raw[run].items()}; y=d['y']; x=d['x']; times=sorted(y.keys()&x.keys()); y={t:y[t] for t in times}; x={t:x[t] for t in times}; g={t:2*y[t]-x[t]-y[t]**2 for t in times}
    diagnostics[run]={'checkpoints':len(times),'negative':sum(g[t]<-1e-12 for t in times),'above_bound':sum(g[t]>y[t]*(1-y[t])+1e-12 for t in times),'min':min(g.values()),'max':max(g.values())}
    for split in ['train','test']:
        for r in old[split]:
            if r['run']!=run: continue
            t=r['t']; assert r['dest']==t+h and r['future']==y[t+h] and r['y']==y[t]
            b=[y[t],t/h,np.log1p(sum(d['tokens'][u] for u in range(1,t+1)))]; dy=deriv(y,t); dx=deriv(x,t); dg=deriv(g,t)
            for p,dp in [(y,dy),(x,dx),(g,dg)]: assert np.array_equal(dp,deriv({s:v for s,v in p.items() if s<=t},t))
            a=b+list(dy); features={'target':b[:1],'step_compute':b,'history':a,'raw':a+[x[t]],'raw_velocity':a+[x[t],dx[0]],'raw_curvature':a+[x[t],*dx],'shape':a+[g[t]],'shape_velocity':a+[g[t],dg[0]],'shape_curvature':a+[g[t],*dg],'step_shape':b+[g[t]],'step_shape_velocity':b+[g[t],dg[0]],'step_shape_curvature':b+[g[t],*dg]}
            rows.append(dict(run=run,t=t,dest=t+h,split=split,y=y[t],future=y[t+h],features=features))
# Preserve exact original row order and split.
lookup={(r['run'],r['t'],r['split']):r for r in rows}; assert len(lookup)==len(rows)
tr,te=([lookup[(r['run'],r['t'],s)] for r in old[s]] for s in ['train','test']); assert len(tr)+len(te)==len(rows)
assert all(a['dest']<b['t']-h for a in tr for b in te if a['run']==b['run'])
z=logit([r['future'] for r in tr])-logit([r['y'] for r in tr]); cur=logit([r['y'] for r in te]); obs=np.array([r['future'] for r in te]); pred={'persistence':sigmoid(cur),'mean_increment':sigmoid(cur+z.mean())}
for k in tr[0]['features']:
    A=np.array([r['features'][k] for r in tr]); B=np.array([r['features'][k] for r in te]); m=A.mean(0); sd=A.std(0); sd[sd<1e-12]=1; A=(A-m)/sd; B=(B-m)/sd
    beta=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(z-z.mean())); pred[k]=sigmoid(cur+z.mean()+B@beta)
runs=sorted({r['run'] for r in te}); metrics={}; comparisons={}
for k,p in pred.items():
    per={}
    for run in runs:
        mask=np.array([r['run']==run for r in te]); q=p[mask]; a=obs[mask]; bins=[]
        for i in range(5):
            m=(q>=i/5)&(q<(i+1)/5); bins.append(dict(n=int(m.sum()),forecast=float(q[m].mean()) if m.any() else None,observed=float(a[m].mean()) if m.any() else None))
        assert sum(b['n'] for b in bins)==len(q)
        per[run]=dict(log_loss=float(loss(a,q).mean()),squared_error=float(((a-q)**2).mean()),bias=float((q-a).mean()),calibration=bins)
    metrics[k]=dict(per_run=per,macro={m:float(np.mean([v[m] for v in per.values()])) for m in ['log_loss','squared_error','bias']})
for a,b in [('persistence','shape'),('step_compute','step_shape'),('history','shape'),('raw','shape'),('shape','shape_velocity'),('shape_velocity','shape_curvature'),('step_shape','step_shape_velocity'),('step_shape_velocity','step_shape_curvature')]:
    d=loss(obs,pred[a])-loss(obs,pred[b]); per={}
    for run in runs:
        inds=sorted((i for i,r in enumerate(te) if r['run']==run),key=lambda i:te[i]['t']); selected=[]; last=-1
        for i in inds:
            if te[i]['t']>=last: selected.append(i); last=te[i]['dest']
        per[run]=dict(improvement=float(d[inds].mean()),nonoverlap_n=len(selected),nonoverlap_improvement=float(d[selected].mean()))
    vals=[r['improvement'] for r in per.values()]; comparisons[a+'->'+b]=dict(per_run=per,macro=float(np.mean(vals)),run_range=[min(vals),max(vals)])
out=dict(raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),archive_sha256=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest(),numpy=np.__version__,diagnostics=diagnostics,train=[[r['run'],r['t'],r['dest']] for r in tr],test=[[r['run'],r['t'],r['dest']] for r in te],predictions={k:v.tolist() for k,v in pred.items()},metrics=metrics,comparisons=comparisons)
Path(sys.argv[3]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
