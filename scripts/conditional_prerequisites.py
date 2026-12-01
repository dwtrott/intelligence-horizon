"""Exploratory conditional-prerequisite audit on archived Olmo common windows.
Usage: python scripts/conditional_prerequisites.py olmo_common_support.json output.json
No tuning; fixed split, horizon, scale weights and unit ridge penalty.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from baseline_specificity import audit, logit, sig, BATCH

def main(inp,out):
    raw=Path(inp).read_bytes()
    obj=json.loads(raw)
    v=obj['variants']['common_window']
    tr,te=v['train'],v['test']
    assert (len(tr),len(te))==(31,236)
    assert all(max(r['history'])==r['origin'] and min(r['history'])==r['origin']-2*obj['horizon_tokens']//BATCH[r['run']] for r in tr+te)
    assert all(r['run']=='ej79z38y' for r in tr)
    assert max(r['destination'] for r in tr)<min(r['origin'] for r in te if r['run']=='ej79z38y')
    x=np.array([r['features'] for r in tr]); z=np.array([r['features'] for r in te])
    mu=x.mean(0); sd=x.std(0); sd=np.where(sd>1e-12,sd,1)
    x=(x-mu)/sd; z=(z-mu)/sd
    inc=logit([r['y'] for r in tr])-logit([r['persist'] for r in tr])
    p=np.array([r['persist'] for r in te]); offset=logit(p)
    preds={'persistence':p,'mean_increment':sig(offset+inc.mean())}
    def design(a): return np.column_stack([np.ones(len(a)),a])
    def predict(a,b):
        a,b=design(a),design(b)
        beta=np.linalg.solve(a.T@a+np.diag([0]+[1]*(a.shape[1]-1)),a.T@inc)
        return sig(offset+b@beta)
    groups={'ej79z38y':'7B','9o6ojvac':'32B','0ttgnsmq':'32B'}
    run=np.array([r['run'] for r in te])
    diag={}
    for j,n in enumerate((4,6,8,10)):
        a=x[:,:n]; b=z[:,:n]
        name=('history','static','velocity','curvature')[j]
        preds['raw_'+name]=predict(a,b)
        # Ridge leverage is a relative extrapolation diagnostic, not a calibrated uncertainty.
        A=design(a); B=design(b); inv=np.linalg.inv(A.T@A+np.diag([0]+[1]*n))
        h=np.einsum('ij,jk,ik->i',A,inv,A)
        k=np.einsum('ij,jk,ik->i',B,inv,B)
        diag[name]={'train_max_leverage':float(h.max()),'segments':{g:{'median_leverage':float(np.median(k[run==g])),'fraction_above_train_max':float(np.mean(k[run==g]>h.max()))} for g in groups}}
    # Sequential residualization: project each new two-feature block onto all
    # earlier raw features using TRAIN ONLY; retain original feature scaling.
    a=x[:,:4]; b=z[:,:4]
    for j,n in enumerate((4,6,8)):
        X=design(x[:,:n]); Z=design(z[:,:n])
        coef=np.linalg.lstsq(X,x[:,n:n+2],rcond=None)[0]
        u=x[:,n:n+2]-X@coef; w=z[:,n:n+2]-Z@coef
        assert np.max(np.abs(X.T@u))<1e-8
        name=('static','velocity','curvature')[j]
        diag[name]['conditional_train_sd']=u.std(0).tolist()
        diag[name]['conditional_test_rms']={g:np.sqrt(np.mean(w[run==g]**2,axis=0)).tolist() for g in groups}
        a=np.column_stack([a,u]); b=np.column_stack([b,w])
        preds['conditional_'+name]=predict(a,b)
    # audit() expects a named static reference.
    preds['residual_static']=preds['conditional_static']
    result={'status':'exploratory_known_outcomes','input_sha256':hashlib.sha256(raw).hexdigest(),'numpy':np.__version__,'diagnostics':diag,'audit':audit(te,preds,groups,BATCH,obj['horizon_tokens'])}
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
