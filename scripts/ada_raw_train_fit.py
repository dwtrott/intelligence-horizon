"""Frozen raw-score training-only fit. No test data accepted."""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np

RUNS = {'grpo_n8':'3328fff8c1f64f53331f752324074addd0e67e51c054a94b1f55ff8a87693be9',
        'grpo_n16':'4f4ec43cd0c3c551d87788e2b4e358e026d2dc2b6fcc64757fe1f95576d366ff',
        'reinforce_ada_n8':'7a83143d1a80c53fd02d9b14b6137e1af588c852b42fbffe7a11abd92bac5f91'}
COV = 'f630495c07deeb22c69093250861bb9692514901103aa7450fbb20a66c21d2f3'
REV = '60221d1033262a41896415e41fff07b5205490c5'

def load(coverage, archives):
    raw=Path(coverage).read_bytes(); assert hashlib.sha256(raw).hexdigest()==COV
    meta={e['path']:e['metadata'] for e in json.loads(raw)['files'] if e['split']=='train'}
    data={}; panels={}; seen=set(); total=0
    for path in archives:
        b=Path(path).read_bytes(); sha=hashlib.sha256(b).hexdigest()
        with zipfile.ZipFile(path) as z: j=json.loads(z.read('counts.json'))
        run=j['run']; assert run in RUNS and sha==RUNS[run] and run not in seen
        seen.add(run); assert j['coverage_sha256']==COV and j['revision']==REV and j['split']=='train'
        assert set(j['files'])=={p for p in meta if p.startswith(run+'/')}
        for p,v in j['files'].items():
            _,task,s,_=p.split('/'); t=int(s.split('_')[-1]); c=v['counts']
            assert v['metadata']==meta[p] and v['n']==64 and all(type(k)==str and len(k)==64 and type(x)==int and 0<=x<=64 for k,x in c.items())
            ids=sorted(c); assert ids and panels.setdefault(task,ids)==ids
            data[run,task,t]=np.array([c[k] for k in ids],dtype=float); total+=64*len(ids)
    assert seen==set(RUNS) and len(data)==54
    return data,dict(files=len(data),responses=total,items={k:len(v) for k,v in panels.items()},archive_sha256=RUNS)

def derivatives(times, counts):
    x=(np.asarray(times)-times[-1])/100; assert len(x)==5 and np.all(np.diff(x)>0)
    p=counts/64; v=p*(1-p)/63
    W=np.linalg.pinv(np.column_stack([np.ones(5),x,x*x])); W[2]*=2
    out={}
    for k,w in zip(('v','a'),W[1:]):
        d=w@p; raw=float(np.mean(d*d)); noise=float(np.mean((w*w)@v))
        out.update({k:float(d.mean()),'e'+k:raw-noise,'u'+k:raw,'noise_'+k:noise})
    return out

def rows(data):
    out=[]
    for run in RUNS:
        for o in range(250,401,50):
            ts=list(range(o-200,o+1,50)); c=np.stack([data[run,'minerva_math',t] for t in ts]); y=np.array([data[run,'olympiadbench',t].mean()/64 for t in ts]); a=float(y[-1]);
            f=dict(step=o/100,target=a,target_slope=float(np.polyfit((np.array(ts)-o)/100,y,1)[0]),minerva=float(c[-1].mean()/64),**derivatives(ts,c))
            out.append(dict(run=run,origin=o,past=ts,destination=o+100,f=f,actual=float(data[run,'olympiadbench',o+100].mean()/64)))
    assert len(out)==12 and max(r['destination'] for r in out)==500
    return out

def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def fit(rs):
    h=['step','target','target_slope']; s=h+['minerva']; v=s+['v']; a=v+['a']; e=a+['ev']
    models={'step':['step'],'target':['target'],'history':h,'static':s,'velocity':v,'acceleration':a,'energy_velocity':e,'energy_acceleration':e+['ea'],'uncorrected_velocity':a+['uv'],'uncorrected_acceleration':a+['uv','ua']}
    y=np.array([r['actual'] for r in rs]); p=np.array([r['f']['target'] for r in rs]); inc=logit(y)-logit(p)
    pred={'persistence':p}; params={}
    for name,cols in models.items():
        X=np.array([[r['f'][k] for k in cols] for r in rs]); mu=X.mean(axis=0); sd=X.std(axis=0); sd=np.where(sd>1e-12,sd,1.)
        Z=np.column_stack([np.ones(len(X)),(X-mu)/sd]); beta=np.linalg.solve(Z.T@Z+np.diag([0]+[1]*len(cols)),Z.T@inc)
        params[name]=dict(columns=cols,mean=mu.tolist(),scale=sd.tolist(),beta=beta.tolist()); pred[name]=sigmoid(logit(p)+Z@beta)
    metrics={k:dict(log_loss=float(np.mean(-y*np.log(z)-(1-y)*np.log1p(-z))),squared_error=float(np.mean((z-y)**2)),bias=float(np.mean(z-y))) for k,z in pred.items()}
    return dict(parameters=params,training_metrics=metrics,rows=rs,training_predictions={k:v.tolist() for k,v in pred.items()})

if __name__=='__main__':
    data,audit=load(sys.argv[1],sys.argv[2:5]); result=dict(audit=audit,**fit(rows(data)),numpy=np.__version__,warning='Training fit only, not forecast validation. Raw grading and independent sampling unverified; related runs.')
    Path(sys.argv[5]).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
