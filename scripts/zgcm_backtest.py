"""Independent-family replication using the frozen ZGCM coordinate manifest.
Fetch public observations only; no inference, no tuning, no interpolation.
"""
import hashlib,json,pathlib,sys
import numpy as np
from zgcm_coverage import fetch,RUNS
from olmo_common_support import deriv
from baseline_specificity import audit,logit,sig

def main(manifest,out):
    m=json.loads(pathlib.Path(manifest).read_text())
    run=m['run']; coord,metrics=RUNS[run]; panel={}
    for name,key in metrics.items():
        a,b=[fetch(run,coord,key,n) for n in (500,2000)]
        assert a==b, 'sampling budgets disagree in coordinates or scores'
        keys=sorted(b)
        assert hashlib.sha256(json.dumps(keys).encode()).hexdigest()==m['coordinate_sha256']
        assert all(t==s for t,(s,v) in b.items())
        panel[name]={t:v for t,(s,v) in b.items()}
    steps=sorted(panel['target']); H=m['horizon']; W=m['history']; C=m['cutoff']
    assert all(set(p)==set(steps) for p in panel.values())
    assert all(0<=v<=1 for k in ('target','arithmetic') for v in panel[k].values())
    assert all(v>=0 for k in ('validation_ce','gold_math') for v in panel[k].values())
    eligible=[s for s in steps if s-W in steps and s+H in steps and sum(s-W<=t<=s for t in steps)>=m['min_history']]
    assert [s for s in eligible if s+H<C]==m['train']
    assert [s for s in eligible if s-W>=C]==m['test']
    def feat(s,p):
        hist=sorted(t for t in p['target'] if s-W<=t<=s)
        assert hist[0]==s-W and hist[-1]==s and len(hist)>=m['min_history']
        d={k:deriv(hist,[sign*p[k][t] for t in hist],s,H) for k,sign in [('target',1),('arithmetic',1),('gold_math',-1)]}
        return [p['validation_ce'][s],float(np.log(s*m['tokens_per_unit'])),p['target'][s],d['target'][0],p['arithmetic'][s],-p['gold_math'][s],d['arithmetic'][0],d['gold_math'][0],d['arithmetic'][1],d['gold_math'][1]],hist
    def rows(split):
        out=[]
        for s in m[split]:
            f,h=feat(s,panel)
            assert (f,h)==feat(s,{k:{t:v for t,v in p.items() if t<=s} for k,p in panel.items()})
            out.append(dict(run=run,origin=s,destination=s+H,history=h,persist=f[2],trend=float(np.clip(f[2]+f[3],1e-6,1-1e-6)),y=panel['target'][s+H],features=f))
        return out
    tr,te=rows('train'),rows('test')
    assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te)
    x=np.array([r['features'] for r in tr]); z=np.array([r['features'] for r in te]); a=np.array([r['persist'] for r in tr]); b=np.array([r['persist'] for r in te]); y=logit([r['y'] for r in tr]); inc=y-logit(a)
    p={'persistence':b,'mean_increment':sig(logit(b)+inc.mean()),'trend':np.array([r['trend'] for r in te])}
    for name,n in [('loss',1),('compute',2),('history',4),('static',6),('velocity',8),('curvature',10)]:
        mu=x[:,:n].mean(0); sd=x[:,:n].std(0); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(x[:,:n]-mu)/sd]); Z=np.column_stack([np.ones(len(z)),(z[:,:n]-mu)/sd]); reg=np.diag([0]+[1]*n)
        for mode,t,offset in [('level',y,0),('residual',inc,logit(b))]:
            beta=np.linalg.solve(X.T@X+reg,X.T@t); p[mode+'_'+name]=sig(offset+Z@beta)
    result=dict(status='frozen_independent_family_replication_single_trajectory',manifest_sha256=hashlib.sha256(pathlib.Path(manifest).read_bytes()).hexdigest(),numpy=np.__version__,panel=panel,train=tr,test=te,audit=audit(te,p,{run:run},{run:m['tokens_per_unit']},H*m['tokens_per_unit']))
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['audit']['metrics'],sort_keys=True))
    print(json.dumps(result['audit']['against_persistence'],sort_keys=True))
    print(json.dumps(result['audit']['against_static'],sort_keys=True))
if __name__=='__main__': main(*sys.argv[1:])
