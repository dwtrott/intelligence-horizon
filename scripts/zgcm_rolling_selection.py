"""Exploratory nested rolling selection on verified ZGCM artifact; no test tuning."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from baseline_specificity import audit,logit,sig,ll
NAMES=[('loss',1),('compute',2),('history',4),('static',6),('velocity',8),('curvature',10)]
def predict(tr,te):
    x,z=[np.array([r['features'] for r in v]) for v in (tr,te)]
    a,b=[np.array([r['persist'] for r in v]) for v in (tr,te)]
    y=logit([r['y'] for r in tr]); inc=y-logit(a)
    p={'persistence':b,'mean_increment':sig(logit(b)+inc.mean()),'trend':np.array([r['trend'] for r in te])}
    for name,n in NAMES:
        mu=x[:,:n].mean(0); sd=x[:,:n].std(0); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(x[:,:n]-mu)/sd]); Z=np.column_stack([np.ones(len(z)),(z[:,:n]-mu)/sd]); reg=np.diag([0]+[1]*n)
        for mode,t,offset in [('level',y,0),('residual',inc,logit(b))]:
            p[mode+'_'+name]=sig(offset+Z@np.linalg.solve(X.T@X+reg,X.T@t))
    return p
def main(src,out):
    raw=Path(src).read_bytes(); obj=json.loads(raw); tr,te=obj['train'],obj['test']; assert (len(tr),len(te))==(33,30)
    assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te)
    for r in tr+te: assert max(r['history'])==r['origin']<r['destination']
    losses={}; inner=[]
    for r in tr:
        fit=[s for s in tr if s['destination']<min(r['history'])]
        if len(fit)<12: continue
        p=predict(fit,[r]); inner.append(dict(origin=r['origin'],n_fit=len(fit)))
        for k,v in p.items(): losses.setdefault(k,[]).append(float(ll(r['y'],v[0])))
    means={k:float(np.mean(v)) for k,v in losses.items()}; assert len(inner)>0
    selected={}; candidates={}; fitted=predict(tr,te)
    for stage,n in [('baseline',3),('static',4),('velocity',5),('curvature',6)]:
        names=['persistence','mean_increment','trend']+[m+'_'+k for k,_ in NAMES[:n] for m in ['level','residual']]
        candidates[stage]=names; selected[stage]=min(names,key=lambda k:(means[k],k))
    run=te[0]['run']; coords={run:4194304}; groups={run:run}; h=24000*4194304
    pred={k:fitted[v] for k,v in selected.items()}; pred['persistence']=fitted['persistence']; pred['residual_static']=pred['static']
    # audit expects this legacy key; alias the selected static candidate rather than change audit semantics.
    result=audit(te,pred,groups,coords,h)
    contrasts={}
    for a,b in [('baseline','static'),('static','velocity'),('velocity','curvature'),('baseline','velocity')]:
        contrasts[a+'->'+b]=audit(te,{'persistence':pred[a],'residual_static':pred[b]},groups,coords,h)['against_persistence']['residual_static']
    # The replicated fixed fits must match the CI archive, within roundoff.
    assert all(np.allclose(fitted[k],v,rtol=0,atol=1e-12) for k,v in obj['audit']['predictions'].items())
    result=dict(status='exploratory_known_outcomes_training_only_selection',input_sha256=hashlib.sha256(raw).hexdigest(),numpy=np.__version__,inner=inner,inner_means=means,candidates=candidates,selected=selected,audit=result,contrasts=contrasts)
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
