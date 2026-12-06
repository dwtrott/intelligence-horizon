import json, sys, itertools
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, cholesky

src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'../2026-12-06-flip-oscillatory/inputs.json'
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
rng=np.random.default_rng(1206)
z=np.exp(2j*np.pi*np.arange(1024)/1024); h=2*np.sin(np.pi/2048)
gains=np.arange(161)/40

def channel(A,b,c):
    M=z[:,None,None]*np.eye(len(A))-A
    v=np.linalg.solve(M,np.broadcast_to(b,(len(z),len(b)))[...,None])[...,0]@c
    sep=np.linalg.svd(M,compute_uv=False)[:,-1].min()-h
    lip=np.linalg.norm(b)*np.linalg.norm(c)/sep**2 if sep>0 else np.inf
    bound=np.max(np.abs(v))+lip*h
    return v,lip,bound

def make(A,b,c,r,method):
    P=solve_discrete_lyapunov(A,np.outer(b,b)); Q=solve_discrete_lyapunov(A.T,np.outer(c,c))
    if method=='pca':
        V=np.linalg.eigh(P)[1][:,-r:]; T=V.T
    else:
        L=cholesky(P,lower=True); R=cholesky(Q,lower=True)
        U,s,Vh=np.linalg.svd(R.T@L); V=L@Vh[:r].T/np.sqrt(s[:r]); T=(U[:,:r].T@R.T)/np.sqrt(s[:r,None])
        assert np.max(np.abs(T@V-np.eye(r)))<1e-7
    return T@A@V,T@b,V.T@c

def counts(left,right):
    A,b,c=left; D,p,q=right
    J=np.block([[np.broadcast_to(A,(len(gains),*A.shape)), gains[:,None,None]*np.outer(b,q)],[gains[:,None,None]*np.outer(p,c),np.broadcast_to(D,(len(gains),*D.shape))]])
    # np.block concatenates on last two axes
    rad=np.abs(np.linalg.eigvals(J)); return np.where(np.any(np.abs(rad-1)<1e-9,axis=1),-1,np.sum(rad>1,axis=1))

def loop(left,right):
    a,al,ab=channel(*left); b,bl,bb=channel(*right)
    return a*b,al*bb+bl*ab

def first(v):
    ix=np.flatnonzero(v>0); return float(gains[ix[0]]) if len(ix) else None

mods={}
for row in json.loads(src.read_text())['weights']:
    A=np.array(row['W']); A*=.8/np.linalg.norm(A,2); b=rng.normal(size=len(A)); b/=np.linalg.norm(b); c=rng.normal(size=len(A)); c/=np.linalg.norm(c)
    mods[row['seed']]={(8,'full'):(A,b,c),**{(r,m):make(A,b,c,r,m) for r in (1,2,4) for m in ('pca','balanced')}}
rows=[]
for i,j in itertools.combinations(mods,2):
    L,lip=loop(mods[i][8,'full'],mods[j][8,'full']); truth=counts(mods[i][8,'full'],mods[j][8,'full'])
    for r in (1,2,4):
        for method in ('pca','balanced'):
            left,right=mods[i][r,method],mods[j][r,method]; est=counts(left,right); Lt,lipt=loop(left,right)
            stable=all(np.max(np.abs(np.linalg.eigvals(a[0])))<1 for a in (left,right))
            margin=np.min(np.abs(1-gains[:,None]**2*L)-gains[:,None]**2*np.abs(Lt-L),axis=1)-gains**2*(2*lip+lipt)*h
            cert=(margin>0)&stable; cert[0]=stable
            valid=(truth>=0)&(est>=0); false_stable=np.sum(valid&(truth>0)&(est==0)); false_unstable=np.sum(valid&(truth==0)&(est>0))
            rows.append(dict(i=i,j=j,rank=r,method=method,err=float(np.max(np.abs(L-Lt))),true_first=first(truth),pred_first=first(est),false_stable=int(false_stable),false_unstable=int(false_unstable),valid=int(valid.sum()),cert=int(cert.sum()),cert_wrong=int(np.sum(cert&(truth!=est))),isolated_stable=stable,truth=''.join('x' if v<0 else format(v,'x') for v in truth),pred=''.join('x' if v<0 else format(v,'x') for v in est),certificate=''.join('1' if v else '0' for v in cert)))

def aggregate(rows):
    result=[]
    for r in (1,2,4):
        for m in ('pca','balanced'):
            a=[v for v in rows if v['rank']==r and v['method']==m]; both=[v for v in a if v['true_first'] is not None and v['pred_first'] is not None]
            result.append(dict(rank=r,method=m,mean_err=float(np.mean([v['err'] for v in a])),wrong=sum(v['false_stable']+v['false_unstable'] for v in a),false_stable=sum(v['false_stable'] for v in a),valid=sum(v['valid'] for v in a),cert=sum(v['cert'] for v in a),cert_wrong=sum(v['cert_wrong'] for v in a),threshold_mae=float(np.mean([abs(v['true_first']-v['pred_first']) for v in both])) if both else None,both=len(both),censor_mismatch=sum((v['true_first'] is None)!=(v['pred_first'] is None) for v in a),isolated_failures=sum(not v['isolated_stable'] for v in a)))
    return result
agg=aggregate(rows)
sens={str(k):aggregate([v for v in rows if k not in (v['i'],v['j'])]) for k in mods}
obj=dict(rows=rows,aggregate=agg,leave_one_network_out=sens,baseline_wrong=int(sum(sum(c not in '0x' for c in v['truth']) for v in rows if v['rank']==1 and v['method']=='pca')))
out.mkdir(exist_ok=True,parents=True); (out/'results.json').write_text(json.dumps(obj,indent=2)+'\n')
print(json.dumps(dict(aggregate=agg,baseline_wrong=obj['baseline_wrong']),indent=2))
