import json,itertools,sys
from pathlib import Path
import numpy as np
from scipy.linalg import hankel
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'../2026-12-06-flip-oscillatory/inputs.json'
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
rng=np.random.default_rng(1206); obs=np.random.default_rng(81206)
mods={}; ranks=(1,2,4,8); gains=np.arange(81)/20; h=.08
for row in json.loads(src.read_text())['weights']:
    A=np.array(row['W']); A*=.8/np.linalg.norm(A,2)
    b=rng.normal(size=len(A)); b/=np.linalg.norm(b)
    c=rng.normal(size=len(A)); c/=np.linalg.norm(c)
    mods[row['seed']]=(A,b,c)
def response(m,u,nonlinear=True):
    A,b,c=m; x=np.zeros(len(b)); y=[]
    for v in u:
        x=A@x+b*v
        if nonlinear: x=np.tanh(x)
        y.append(c@x)
    return np.array(y)
def realize(mom,r):
    H=hankel(mom[:8],mom[7:15]); H1=hankel(mom[1:9],mom[8:16])
    U,s,Vh=np.linalg.svd(H); root=np.sqrt(s[:r]);
    if np.min(root)<1e-10: return None
    A=(U[:,:r].T@H1@Vh[:r].T)/root[:,None]/root[None,:]
    b=root*Vh[:r,0]; c=U[0,:r]*root
    return (A,b,c) if np.max(np.abs(np.linalg.eigvals(A)))<1 else None
def counts(m,n):
    A,b,c=m; D,p,q=n
    J=np.block([[np.broadcast_to(A,(len(gains),*A.shape)),gains[:,None,None]*np.outer(b,q)],[gains[:,None,None]*np.outer(p,c),np.broadcast_to(D,(len(gains),*D.shape))]])
    return np.max(np.abs(np.linalg.eigvals(J)),axis=1)>1
zero=(np.zeros((1,1)),np.zeros(1),np.zeros(1))
pairs=list(itertools.combinations(mods,2)); truth={p:counts(*(mods[k] for k in p)) for p in pairs}
val={k:obs.choice([-0.1,0.1],(6,20)) for k in mods}
test={k:np.concatenate([obs.choice([-a,a],(6,20)) for a in (.05,.15)]) for k in mods}
vy={k:np.array([response(m,u) for u in val[k]]) for k,m in mods.items()}
def score(m,us,ys): return float(np.mean((np.array([response(m,u,False) for u in us])-ys)**2))
channels=[]; forecasts=[]
for eta in (1e-5,1e-4,1e-3):
    bias=np.array([h*h/3*.8**j*sum(.8**(2*k) for k in range(j+1)) for j in range(16)])
    bound=np.linalg.norm(hankel((bias+eta/h)[:8],(bias+eta/h)[7:15]),'fro')
    for trial in range(12):
        fitted={}; selected={}
        for k,m in mods.items():
            plus=response(m,[h]+[0]*15); minus=response(m,[-h]+[0]*15)
            noise=obs.uniform(-eta,eta,(8,2,16)); moments=((plus-minus)+noise[:,0]-noise[:,1]).mean(axis=0)/(2*h)
            singular=np.linalg.svd(hankel(moments[:8],moments[7:15]),compute_uv=False)
            true_mom=response(m,[1]+[0]*15,False)
            assert np.all(np.abs(moments-true_mom)<=bias+eta/h+1e-12)
            candidates={r:realize(moments,r) for r in ranks}; eligible={r:v for r,v in candidates.items() if v is not None}
            rank=min(eligible,key=lambda r:score(eligible[r],val[k],vy[k])) if eligible else 0
            selected[k]=eligible.get(rank,zero); fitted[k]=candidates
            # Test targets created only after rank selection.
            ys=np.array([response(m,u) for u in test[k]])
            for r,v in {**candidates,'selected':selected[k],'null':zero}.items():
                channels.append(dict(eta=eta,trial=trial,seed=k,method=str(r),selected_rank=rank,rank_lb=int(np.sum(singular>bound)),bound=float(bound),mse=score(v,test[k],ys) if v is not None else None))
        for p in pairs:
            for r in (*ranks,'selected','null'):
                ms=[selected[k] if r=='selected' else zero if r=='null' else fitted[k][r] for k in p]
                pred=counts(*ms) if all(m is not None for m in ms) else None
                t=truth[p]; ix=np.flatnonzero(t); jx=np.flatnonzero(pred) if pred is not None else []
                forecasts.append(dict(eta=eta,trial=trial,pair=list(p),method=str(r),wrong=int(np.sum(pred!=t)) if pred is not None else None, false_stable=int(np.sum(t&~pred)) if pred is not None else None,first_true=float(gains[ix[0]]) if len(ix) else None,first_pred=float(gains[jx[0]]) if len(jx) else None,truth=''.join(map(str,t.astype(int))),pred=''.join(map(str,pred.astype(int))) if pred is not None else None))

def summarize(cs,fs):
    out=[]
    for eta in (1e-5,1e-4,1e-3):
        for r in (*map(str,ranks),'selected','null'):
            c=[v for v in cs if v['eta']==eta and v['method']==r]; f=[v for v in fs if v['eta']==eta and v['method']==r]; cv=[v for v in c if v['mse'] is not None]; fv=[v for v in f if v['wrong'] is not None]; both=[v for v in fv if v['first_true'] is not None and v['first_pred'] is not None]
            out.append(dict(eta=eta,method=r,channel_coverage=len(cv),pair_coverage=len(fv),mse=float(np.mean([v['mse'] for v in cv])) if cv else None,wrong=sum(v['wrong'] for v in fv),false_stable=sum(v['false_stable'] for v in fv),threshold_mae=float(np.mean([abs(v['first_true']-v['first_pred']) for v in both])) if both else None,threshold_both=len(both),censor_mismatch=sum((v['first_true'] is None)!=(v['first_pred'] is None) for v in fv)))
    return out
summary=summarize(channels,forecasts)
sensitivity={str(k):summarize([v for v in channels if v['seed']!=k],[v for v in forecasts if k not in v['pair']]) for k in mods}
obj=dict(summary=summary,channels=channels,forecasts=forecasts,sensitivity=sensitivity)
out.mkdir(parents=True,exist_ok=True); (out/'results.json').write_text(json.dumps(obj,indent=2)+'\n')
print(json.dumps(summary,indent=2))
