"""Frozen protocol f4f9786bfbe890fe18947f386e360e1292cb18c5. CPU-only."""
import json, math, hashlib, sys, pathlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from olmo_sampled_coverage import QUERY
EARLY={'y':'val/acc/mean/MATH##AIME','x':'val/acc/mean/GPQA','ny':'val/acc/n_resps/MATH##AIME','nx':'val/acc/n_resps/GPQA'}
MODERN={'y':'val-core/math_dapo/acc/mean@32','x':'val-aux/math_dapo/acc/best@2/mean','tokens':'perf/total_num_tokens'}
RUNS={'vai3lh0e':EARLY,'0qjd0wap':MODERN,'ow47vvon':MODERN,'2tm54kh5':MODERN}
EPS=1e-4
def finite(v): return type(v) in (int,float) and math.isfinite(v)
def fetch(run,metrics,budget):
    specs=[json.dumps(dict(keys=['_step',k],samples=budget)) for k in metrics.values()]
    body=json.dumps(dict(query=QUERY,variables=dict(project='DAPO Reproduction on verl',entity='verl-org',name=run,specs=specs))).encode()
    req=urllib.request.Request('https://api.wandb.ai/graphql',data=body,headers={'Content-Type':'application/json','User-Agent':'intelligence-horizon/1.0'})
    with urllib.request.urlopen(req,timeout=60) as f: d=json.load(f)
    if d.get('errors'): raise ValueError('GraphQL error')
    histories=d['data']['project']['run']['sampledHistory']
    assert len(histories)==len(metrics)
    out={}
    for (n,k),rows in zip(metrics.items(),histories):
        if isinstance(rows,str): rows=json.loads(rows)
        assert len(rows)<budget
        points={}
        for row in rows:
            t,v=row.get('_step'),row.get(k)
            if v is None: continue
            assert finite(t) and int(t)==t and finite(v)
            t=int(t)
            assert t not in points or points[t]==v
            assert 0<=v<=1 if n in ('x','y') else v>0
            points[t]=v
        out[n]=points
    return out
def acquire(run):
    a=fetch(run,RUNS[run],2000); b=fetch(run,RUNS[run],4000)
    assert a==b,(run,'budget disagreement')
    expected={'vai3lh0e':range(165,386,5),'0qjd0wap':range(0,486,5),'ow47vvon':range(0,201,10),'2tm54kh5':range(0,301,10)}[run]
    assert all(sorted(a[k])==list(expected) for k in ('x','y')),(run,'coverage drift')
    if run=='vai3lh0e': assert all(sorted(a[k])==list(expected) for k in ('ny','nx'))
    return run,a
def logit(y):
    p=np.clip(y,EPS,1-EPS);return np.log(p/(1-p))
def sigmoid(z): return np.clip(1/(1+np.exp(-np.clip(z,-700,700))),EPS,1-EPS)
def derivatives(points,t,h):
    tt=sorted(s for s in points if t-h<=s<=t)
    assert len(tt)>=5 and tt[-1]==t
    u=(np.array(tt)-t)/h
    X=np.stack([np.ones(len(u)),u,u*u/2],axis=1)
    w=np.exp(u)
    b=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([0,.01,.01]),X.T@(w*np.array([points[s] for s in tt])))
    return list(map(float,b[1:]))
def panel(run,d,h,modern):
    y,x=d['y'],d['x']
    required=['y','x'] if modern else ['y','x','ny','nx']
    common=sorted(set.intersection(*(set(d[k]) for k in required)))
    yy={t:y[t] for t in common};xx={t:x[t] for t in common}
    rows=[]; excluded=[]
    for t in common:
        if modern:
            split=('train' if 40<=t<=200 else 'test' if t>=285 else None) if run=='0qjd0wap' else 'test'
        else: split='train' if 185<=t<=250 else 'test' if 295<=t<=365 else None
        if split is None:continue
        if t+h not in yy or sum(t-h<=s<=t for s in common)<5:
            excluded.append([t,'destination/history']);continue
        if modern and any(s not in d['tokens'] for s in range(1,t+1)):
            excluded.append([t,'token gap']);continue
        base=[yy[t],t/h]
        if modern:base.append(math.log1p(sum(d['tokens'][s] for s in range(1,t+1))))
        dy=derivatives(yy,t,h);dx=derivatives(xx,t,h)
        assert dy==derivatives({s:v for s,v in yy.items() if s<=t},t,h)
        assert dx==derivatives({s:v for s,v in xx.items() if s<=t},t,h)
        rows.append(dict(run=run,split=split,t=t,dest=t+h,y=yy[t],future=yy[t+h],base=base,dy=dy,x=xx[t],dx=dx))
    return rows,excluded
def features(r,kind):
    if kind=='target':return r['base'][:1]
    a=r['base'][:]
    if kind=='step_compute':return a
    a+=r['dy']
    if kind=='history':return a
    a+=[r['x']]
    if kind=='static':return a
    a+=r['dx'][:1]
    if kind=='velocity':return a
    return a+r['dx'][1:]
def losses(y,p):return -y*np.log(p)-(1-y)*np.log1p(-p)
def metric(y,p):
    return dict(log_loss=float(np.mean(losses(y,p))),squared_error=float(np.mean((y-p)**2)),bias=float(np.mean(p-y)),calibration=[dict(lo=i/5,hi=(i+1)/5,n=int(mask.sum()),forecast=float(p[mask].mean()) if mask.any() else None,observed=float(y[mask].mean()) if mask.any() else None) for i in range(5) for mask in [(p>=i/5)&(p<(i+1)/5 if i<4 else (p>=i/5)&(p<=1))]])
def block_summary(rows,d,h):
    t=np.array([r['t'] for r in rows]);blocks=[];i=0
    while i<len(t):
        j=np.searchsorted(t,t[i]+3*h)
        if j>=len(t):break
        blocks.append(np.arange(i,j));i=j
    nonoverlap=[];last=-math.inf
    for i,s in enumerate(t):
        if s>=last:nonoverlap.append(i);last=s+h
    rng=np.random.default_rng(20261201)
    interval=None
    if len(blocks)>=2:
        vals=[float(np.mean(d[np.concatenate([blocks[k] for k in rng.integers(len(blocks),size=len(blocks))])])) for _ in range(2000)]
        interval=np.quantile(vals,[.025,.975]).tolist()
    return dict(improvement=float(d.mean()),nonoverlap_n=len(nonoverlap),nonoverlap_improvement=float(d[nonoverlap].mean()),full_blocks=len(blocks),descriptive_95=interval)
def emergence(d,h):
    y=d['y'];ts=sorted(y);out={}
    for th in (.4,.5):
        eligible=[];events=set()
        for t in ts:
            if t+h not in y or y[t]>=th:continue
            eligible.append(t)
            for j,s in enumerate(ts[:-1]):
                if t<s<=t+h and y[s]>=th and y[ts[j+1]]>=th and (j==0 or y[ts[j-1]]<th):
                    events.add(s);break
        out[str(th)]=dict(eligible=len(eligible),confirmed_crossings=sorted(events))
    return out
def evaluate(raw,runids,h,modern):
    rows=[]; exclusions={}
    for run in runids:
        r,e=panel(run,raw[run],h,modern);rows+=r;exclusions[run]=e
    tr=[r for r in rows if r['split']=='train'];te=[r for r in rows if r['split']=='test']
    assert len(tr)>=10 and te
    for a in tr:
        for b in te:
            if a['run']==b['run']: assert a['dest']<b['t']-h
    z=logit([r['future'] for r in tr])-logit([r['y'] for r in tr])
    cur=logit([r['y'] for r in te]); y=np.array([r['future'] for r in te])
    pred={'persistence':sigmoid(cur),'mean_increment':sigmoid(cur+z.mean())}
    for kind in ('target','step_compute','history','static','velocity','curvature'):
        X=np.array([features(r,kind) for r in tr]); Z=np.array([features(r,kind) for r in te])
        mu=X.mean(0);sd=X.std(0);sd[sd<1e-12]=1
        X=(X-mu)/sd;Z=(Z-mu)/sd
        b=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(z-z.mean()))
        pred[kind]=sigmoid(cur+z.mean()+Z@b)
    runs=sorted(set(r['run'] for r in te));metrics={}; comparisons={}
    for kind,p in pred.items():
        per={r:metric(y[m],p[m]) for r in runs for m in [np.array([v['run']==r for v in te])]}
        metrics[kind]=dict(per_run=per,macro={k:float(np.mean([v[k] for v in per.values()])) for k in ('log_loss','squared_error','bias')})
    for a,b in [('persistence','static'),('mean_increment','static'),('history','static'),('static','velocity'),('velocity','curvature')]:
        d=losses(y,pred[a])-losses(y,pred[b])
        comparisons[a+'->'+b]={r:block_summary([v for v in te if v['run']==r],d[m],h) for r in runs for m in [np.array([v['run']==r for v in te])]}
    return dict(train=tr,test=te,excluded=exclusions,predictions={k:v.tolist() for k,v in pred.items()},metrics=metrics,comparisons=comparisons,emergence={r:emergence(raw[r],h) for r in runids})
def main(rawpath,outpath,mode):
    if mode=='fetch':
        with ThreadPoolExecutor(max_workers=4) as pool: raw=dict(pool.map(acquire,RUNS))
        pathlib.Path(rawpath).write_text(json.dumps(raw,sort_keys=True,indent=2)+'\n')
    data=pathlib.Path(rawpath).read_bytes()
    raw={r:{k:{int(t):v for t,v in p.items()} for k,p in d.items()} for r,d in json.loads(data).items()}
    result=dict(protocol='f4f9786bfbe890fe18947f386e360e1292cb18c5',raw_sha256=hashlib.sha256(data).hexdigest(),numpy=np.__version__,cross_task=evaluate(raw,['vai3lh0e'],20,False),target_shape=evaluate(raw,['0qjd0wap','ow47vvon','2tm54kh5'],40,True))
    pathlib.Path(outpath).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k in ('cross_task','target_shape'):
        v=result[k]; print(k,len(v['train']),len(v['test']),{m:x['macro'] for m,x in v['metrics'].items()},flush=True)
if __name__=='__main__':main(*sys.argv[1:])
