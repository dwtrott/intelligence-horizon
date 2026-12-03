"""Exploratory baseline audit; input archives from prior Olmo and Ada executions."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
EPS=1e-6
BATCH={'ej79z38y':4194304,'9o6ojvac':8388608,'0ttgnsmq':8388608}
def logit(p):
    p=np.clip(p,EPS,1-EPS); return np.log(p/(1-p))
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def ll(y,p):
    p=np.clip(p,EPS,1-EPS); return -y*np.log(p)-(1-y)*np.log1p(-p)
def audit(rows,preds,groups,coordinates,h):
    y=np.array([r['y'] for r in rows]); p={k:np.asarray(v) for k,v in preds.items()}
    run=np.array([r['run'] for r in rows]); gs=np.array([groups[r] for r in run]); ug=sorted(set(gs)); ur=sorted(set(run))
    def macro(q): return float(np.mean([q[gs==g].mean() for g in ug]))
    w=np.array([1/np.sum(gs==g) for g in gs]); w/=w.sum()
    def metric(v):
        bins=[]
        for j in range(10):
            m=np.minimum(9,(10*v).astype(int))==j
            if m.any(): bins.append([j,int(m.sum()),float(np.average(v[m],weights=w[m])),float(np.average(y[m],weights=w[m]))])
        return dict(micro=float(ll(y,v).mean()),macro=macro(ll(y,v)),brier=macro((v-y)**2),bias=macro(v-y),bins=bins)
    origin=np.array([r['origin']*coordinates[r['run']] for r in rows]); dest=np.array([r['destination']*coordinates[r['run']] for r in rows]); assert np.all(dest-origin==h)
    keep=[]; blocks={}
    for r in ur:
        ids=np.where(run==r)[0]; ids=ids[np.argsort(origin[ids])]; end=-1; blocks[r]=[]
        for i in ids:
            if origin[i]>=end: keep.append(i); end=dest[i]
            # Require observation at or beyond 3 horizons to qualify a complete block.
            if origin[ids[-1]]>=origin[i]+3*h: blocks[r].append(ids[(origin[ids]>=origin[i])&(origin[ids]<origin[i]+3*h)])
    keep=np.array(keep)
    def contrast(a,b):
        q=ll(y,p[a])-ll(y,p[b]); lo=[];hi=[]
        for g in ug:
            rg=[r for r in ur if groups[r]==g]; vals=[[q[ids].mean() for ids in blocks[r]] for r in rg]
            if any(not v for v in vals): break
            weights=np.array([np.sum(run==r) for r in rg]);lo.append(np.average([min(v) for v in vals],weights=weights));hi.append(np.average([max(v) for v in vals],weights=weights))
        return dict(micro=float(q.mean()),macro=macro(q),by_run={r:float(q[run==r].mean()) for r in ur},nonoverlap_n=len(keep),nonoverlap_macro=float(np.mean([q[keep[gs[keep]==g]].mean() for g in ug])),block_range=[float(np.mean(lo)),float(np.mean(hi))] if len(lo)==len(ug) else None)
    return dict(metrics={k:metric(v) for k,v in p.items()},against_persistence={k:contrast('persistence',k) for k in p if k!='persistence'},against_static={k:contrast(k,'residual_static') for k in p if k!='residual_static'},predictions={k:v.tolist() for k,v in p.items()})
def olmo(obj):
    v=obj['variants']['common_window'];tr=v['train'];te=v['test'];assert (len(tr),len(te))==(31,236)
    for r in tr+te: assert max(r['history'])==r['origin'] and all(t<=r['origin'] for t in r['history'])
    assert all(r['run']=='ej79z38y' for r in tr);assert max(r['destination'] for r in tr)<min(r['origin'] for r in te if r['run']=='ej79z38y')
    x=np.array([r['features'] for r in tr]);z=np.array([r['features'] for r in te]);a=np.array([r['persist'] for r in tr]);b=np.array([r['persist'] for r in te]);y=np.array([r['y'] for r in tr]);inc=logit(y)-logit(a)
    pred={'persistence':b,'trend':np.array([r['trend'] for r in te]),'mean_increment':sig(logit(b)+inc.mean())}
    for name,cols in [('target',[2]),('target_history',[2,3]),('loss_compute',[0,1]),('history',list(range(4))),('static',list(range(6))),('velocity',list(range(8))),('curvature',list(range(10)))]:
        xx=x[:,cols];zz=z[:,cols];mu=xx.mean(0);sd=xx.std(0);sd=np.where(sd>1e-12,sd,1);X=np.column_stack([np.ones(len(x)),(xx-mu)/sd]);Z=np.column_stack([np.ones(len(z)),(zz-mu)/sd]);reg=np.diag([0]+[1]*len(cols))
        for mode,t,offset in [('level',logit(y),0),('residual',inc,logit(b))]:
            beta=np.linalg.solve(X.T@X+reg,X.T@t);pred[mode+'_'+name]=sig(offset+Z@beta)
    return audit(te,pred,{'ej79z38y':'7B','9o6ojvac':'32B','0ttgnsmq':'32B'},BATCH,obj['horizon_tokens'])
def ada(obj,scenario):
    rows=obj[scenario]['predictions']; keys=list(obj[scenario]['metrics']); runs={r['run']:r['run'] for r in rows}
    return audit(rows,{k:[r[k] for r in rows] for k in keys},runs,{r:1 for r in runs},100)
def main(a,b,out):
    raw=[Path(p).read_bytes() for p in (a,b)]; x,y=map(json.loads,raw)
    result=dict(status='exploratory_known_outcomes',sha256=[hashlib.sha256(r).hexdigest() for r in raw],numpy=np.__version__,olmo=olmo(x),ada_primary=ada(y,'primary'),ada_reduced=ada(y,'reduced'))
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
