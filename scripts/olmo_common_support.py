"""Exploratory matched-window reanalysis of verified Olmo artifact 15458159853.
Run: python scripts/olmo_common_support.py olmo_proxy_backtest.json output.json
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

H = 83886080000
BATCH = {'ej79z38y':4194304,'9o6ojvac':8388608,'0ttgnsmq':8388608}
EPS = 1e-6

def deriv(steps, values, origin, delta):
    x = (np.asarray(steps)-origin)/delta
    assert len(x)>=5 and x[-1]==0 and np.all(np.diff(x)>0)
    a = np.column_stack([np.ones(len(x)),x])
    return (float(np.linalg.lstsq(a,values,rcond=None)[0][1]),
            float(2*np.linalg.lstsq(np.column_stack([a,x*x]),values,rcond=None)[0][2]))

def rebuild(r, p, common):
    s=r['origin']; d=H//BATCH[r['run']]
    assert r['destination']==s+d
    if common:
        if s-2*d not in p: return None
        hist=sorted(k for k in p if s-2*d<=k<=s)
    else: hist=r['history']
    if len(hist)<5: return None
    f=list(r['features'])
    for key,sign,i,j in [('target',1,3,None),('arithmetic',-1,6,8),('gold_math_bpb',-1,7,9)]:
        v,c=deriv(hist,[sign*p[k][key] for k in hist],s,d)
        f[i]=v
        if j is not None: f[j]=c
    return dict(r,features=f,history=hist,trend=float(np.clip(r['persist']+f[3],EPS,1-EPS)))

def fit(tr,te,n):
    x=np.array([r['features'][:n] for r in tr]); z=np.array([r['features'][:n] for r in te])
    mu=x.mean(0); sd=x.std(0); sd=np.where(sd>1e-12,sd,1)
    a=np.column_stack([np.ones(len(x)),(x-mu)/sd]); b=np.column_stack([np.ones(len(z)),(z-mu)/sd])
    y=np.clip([r['y'] for r in tr],EPS,1-EPS); y=np.log(y/(1-y))
    beta=np.linalg.solve(a.T@a+np.diag([0]+[1]*n),a.T@y)
    return 1/(1+np.exp(-np.clip(b@beta,-30,30)))

def loss(y,p):
    p=np.clip(p,EPS,1-EPS)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def metrics(y,p):
    bins=[]
    for j in range(10):
        m=(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))
        if m.any(): bins.append([j,int(m.sum()),float(p[m].mean()),float(y[m].mean())])
    return dict(n=len(y),log_loss=float(loss(y,p).mean()),brier=float(np.mean((p-y)**2)),bias=float(np.mean(p-y)),bins=bins)

def contrast(rows,y,a,b,groups):
    q=loss(y,a)-loss(y,b); rng=np.random.default_rng(20261201)
    means=[float(q[g].mean()) for g in groups]; out=dict(weighted=float(q.mean()),equal_segment=float(np.mean(means)),equal_trajectory=float((means[0]+np.mean(np.concatenate([q[g] for g in groups[1:]])))/2),segment=means)
    for span in (1,3):
        blocks=[]
        for g in groups:
            t=np.array([rows[i]['origin']*BATCH[rows[i]['run']] for i in g]); assert np.all(np.diff(t)>0)
            bs=[]
            for i in range(len(g)):
                j=np.searchsorted(t,t[i]+span*H)
                if j<len(g): bs.append(g[i:j+1])
            if not bs: break
            blocks.append(bs)
        if len(blocks)!=len(groups): out['block_'+str(span)]=None; continue
        draws=[]
        for _ in range(2000):
            sel=[]
            for g,bs in zip(groups,blocks):
                ids=[]
                while len(ids)<len(g): ids.extend(bs[rng.integers(len(bs))])
                sel.extend(ids[:len(g)])
            draws.append(q[sel].mean())
        out['block_'+str(span)]=dict(interval=np.quantile(draws,[.025,.975]).tolist(),candidate_blocks=list(map(len,blocks)))
    # Greedy nonoverlapping forecast intervals, fixed earliest origin per segment.
    keep=[]
    for g in groups:
        end=-1
        for i in g:
            if rows[i]['origin']>=end: keep.append(i); end=rows[i]['destination']
    out['nonoverlap']=dict(n=len(keep),mean=float(q[keep].mean()))
    return out

def main(inp,out):
    raw=Path(inp).read_bytes(); obj=json.loads(raw); assert obj['status']=='complete'
    assert all(a['status']=='verified_exact' for a in obj['coordinate_audit'])
    panels={r:{int(k):v for k,v in p.items()} for r,p in obj['panels'].items()}
    pairs={}
    for split in ('train','test'):
        pairs[split]=[]
        for r in obj[split]:
            p=panels[r['run']]; old=rebuild(r,p,False); new=rebuild(r,p,True)
            assert np.allclose(old['features'],r['features'],atol=1e-10,rtol=1e-9)
            if new is not None:
                truncated={k:v for k,v in p.items() if k<=r['origin']}
                assert rebuild(r,truncated,True)==new
                pairs[split].append((old,new))
    result=dict(input_sha256=hashlib.sha256(raw).hexdigest(),numpy=np.__version__,status='exploratory_known_outcomes',horizon_tokens=H,window_tokens=2*H,counts={s:len(v) for s,v in pairs.items()},segments=list(BATCH),variants={})
    for j,name in enumerate(('five_point','common_window')):
        tr=[p[j] for p in pairs['train']]; te=[p[j] for p in pairs['test']]; y=np.array([r['y'] for r in te]); groups=[np.array([i for i,r in enumerate(te) if r['run']==run]) for run in BATCH]
        preds={k:fit(tr,te,n) for k,n in [('A',1),('B',2),('D',4),('E',6),('F',8),('G',10)]}
        preds.update(persistence=np.array([r['persist'] for r in te]),trend=np.array([r['trend'] for r in te]))
        result['variants'][name]=dict(overall={k:metrics(y,p) for k,p in preds.items()},by_segment={run:{k:metrics(y[g],p[g]) for k,p in preds.items()} for run,g in zip(BATCH,groups)},contrasts={a+'-'+b:contrast(te,y,preds[a],preds[b],groups) for a,b in [('D','E'),('E','F'),('F','G'),('persistence','F'),('trend','F')]},train=tr,test=te,predictions={k:p.tolist() for k,p in preds.items()})
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main(*sys.argv[1:])
