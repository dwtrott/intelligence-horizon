"""Exploratory residual ridge: use frozen common-window archive, no split changes."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
EPS=1e-6
H=83886080000
BATCH={'ej79z38y':4194304,'9o6ojvac':8388608,'0ttgnsmq':8388608}
def logit(p):
    p=np.clip(p,EPS,1-EPS); return np.log(p/(1-p))
def logistic(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def loss(y,p):
    p=np.clip(p,EPS,1-EPS); return -y*np.log(p)-(1-y)*np.log1p(-p)
def metrics(y,p):
    bins=[]
    for j in range(10):
        m=(p>=j/10)&(p<((j+1)/10) if j<9 else p<=1)
        if m.any(): bins.append([j,int(m.sum()),float(p[m].mean()),float(y[m].mean())])
    return dict(log_loss=float(loss(y,p).mean()),brier=float(np.mean((p-y)**2)),bias=float(np.mean(p-y)),bins=bins)
def main(inp,out):
    raw=Path(inp).read_bytes(); v=json.loads(raw)['variants']['common_window']; tr=v['train']; te=v['test']
    for r in tr+te:
        assert max(r['history'])==r['origin'] and r['destination']-r['origin']==H//BATCH[r['run']]
    assert max(r['destination'] for r in tr)<min(r['origin'] for r in te if r['run']==tr[0]['run'])
    x=np.array([r['features'] for r in tr]); z=np.array([r['features'] for r in te]); a=np.array([r['persist'] for r in tr]); b=np.array([r['persist'] for r in te]); y=np.array([r['y'] for r in te]); target=logit([r['y'] for r in tr])-logit(a)
    preds={'persistence':b,'trend':np.array([r['trend'] for r in te]),'mean_increment':logistic(logit(b)+target.mean())}
    for name,n in [('loss_compute_history',4),('static',6),('velocity',8),('curvature',10)]:
        mu=x[:,:n].mean(0); sd=x[:,:n].std(0); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(x[:,:n]-mu)/sd]); Z=np.column_stack([np.ones(len(z)),(z[:,:n]-mu)/sd]); beta=np.linalg.solve(X.T@X+np.diag([0]+[1]*n),X.T@target)
        preds[name]=logistic(logit(b)+Z@beta)
    groups=[np.array([i for i,r in enumerate(te) if r['run']==run]) for run in BATCH]
    rng=np.random.default_rng(20261201); contrasts={}
    for first,second in [('persistence','mean_increment'),('persistence','static'),('persistence','velocity'),('loss_compute_history','static'),('static','velocity'),('velocity','curvature')]:
        q=loss(y,preds[first])-loss(y,preds[second]); keep=[]; blocks=[]
        for g in groups:
            end=-1; t=np.array([te[i]['origin']*BATCH[te[i]['run']] for i in g]); bs=[]
            for k,i in enumerate(g):
                if te[i]['origin']>=end: keep.append(i); end=te[i]['destination']
                j=np.searchsorted(t,t[k]+3*H)
                if j<len(g): bs.append(g[k:j+1])
            blocks.append(bs)
        draws=[]
        if all(blocks):
            for _ in range(2000):
                sel=[]
                for g,bs in zip(groups,blocks):
                    ids=[]
                    while len(ids)<len(g): ids.extend(bs[rng.integers(len(bs))])
                    sel.extend(ids[:len(g)])
                draws.append(q[sel].mean())
        contrasts[first+'-'+second]=dict(mean=float(q.mean()),per_segment=[float(q[g].mean()) for g in groups],nonoverlap_n=len(keep),nonoverlap_mean=float(q[keep].mean()),interval=np.quantile(draws,[.025,.975]).tolist() if draws else None)
    result=dict(input_sha256=hashlib.sha256(raw).hexdigest(),numpy=np.__version__,status='exploratory_known_outcomes',counts={'train':len(tr),'test':len(te)},segments=list(BATCH),metrics={k:metrics(y,p) for k,p in preds.items()},contrasts=contrasts,predictions={k:p.tolist() for k,p in preds.items()})
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
