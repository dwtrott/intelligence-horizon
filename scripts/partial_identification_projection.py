"""Reproduce from pinned archive: python partial_identification_projection.py [llama_format_trajectory.json].
No external network or generated labels. Requires numpy, scipy.
"""
import itertools, json, math, sys
import numpy as np
from scipy.optimize import linprog

COUNTS = {
 'inverted': [(67,228),(129,71),(143,53),(145,56),(136,35),(148,39),(141,36),(151,41),(148,27),(143,26),(146,28),(148,23),(149,25)],
 'wronglabel': [(71,233),(74,228),(69,217),(83,200),(88,198),(71,191),(86,179),(93,185),(93,181),(99,166),(91,178),(98,153),(97,163)]}
N=500
EPS=1e-6
DELTAS=(0,.005,.02,.1,None)
TOL=1e-9

def clip(p): return float(np.clip(p,EPS,1-EPS))
def ent(p): return -sum(x*math.log(x) for x in (p,1-p) if x>0)
def ll(y,p): return -y*math.log(p)-(1-y)*math.log1p(-p)
def centre(l,u):
    if u-l<1e-12: return clip((l+u)/2)
    z=(ent(l)-ent(u))/(u-l)
    return clip(1/(1+math.exp(-z)))
def kl(y,p): return ll(y,p)-ent(y)

def project(lo,hi,h,d):
    n=5+h
    D=np.diff(np.eye(n),n=3,axis=0)
    A=np.concatenate([D,-D]) if d is not None else None
    b=np.full(2*(n-3),d) if d is not None else None
    bounds=list(zip(lo,hi))+[(0.,1.)]*h
    sols=[]
    for sign in (1,-1):
        c=np.zeros(n); c[-1]=sign
        r=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method='highs')
        assert r.success,r.message
        assert all(l-TOL<=x<=u+TOL for x,(l,u) in zip(r.x,bounds))
        assert d is None or np.max(np.abs(D@r.x))<=d+TOL
        sols.append(float(np.clip(r.x[-1],0,1)))
    return sols

def independent_quadratic(lo,hi,h):
    # Use coefficients in basis (1,t,t^2), enumerate vertices of 3D polytope.
    t=np.arange(5+h)-4
    X=np.stack([np.ones_like(t),t,t*t],axis=1)
    lower=np.r_[lo,np.zeros(h)]; upper=np.r_[hi,np.ones(h)]
    A=np.r_[X,-X]; b=np.r_[upper,-lower]
    vals=[]
    for inds in itertools.combinations(range(len(b)),3):
        M=A[list(inds)]
        if abs(np.linalg.det(M))<1e-10: continue
        x=np.linalg.solve(M,b[list(inds)])
        if np.all(A@x<=b+TOL): vals.append(float(X[-1]@x))
    assert vals
    return [min(vals),max(vals)]

def score(rows,key):
    losses=[]; gains=[]; biases=[]; regret=[]; strict=[]
    for r in rows:
        l,u=r['actual']; p=r['pred'][key]; base=r['pred']['midmean5']
        losses.append(sorted([ll(l,p),ll(u,p)]))
        gains.append(sorted([ll(l,base)-ll(l,p),ll(u,base)-ll(u,p)]))
        biases.append([p-u,p-l]); regret.append(max(kl(l,p),kl(u,p)))
        strict.append(ll(l,p))
    avg=lambda a: np.mean(a,axis=0).tolist()
    return dict(strict_log_loss=avg(strict),latent_log_loss_bounds=avg(losses),improvement_vs_midmean5_bounds=avg(gains),calibration_bias_bounds=avg(biases),worst_case_oracle_regret=avg(regret))

def run():
    if len(sys.argv)>1:
        raw=json.load(open(sys.argv[1]));
        for k,counts in COUNTS.items():
            cs=raw['arms'][k]['checkpoints']; assert len(cs)==13
            for i,(a,b) in enumerate(counts):
                c=cs[i]; assert c['step']==i*25 and c['n']==N
                assert np.allclose(c['bounds'],[a/N,(a+b)/N],rtol=0,atol=1e-12)
    rows=[]; maxdiff=0.; maxkl=0.; nlp=0
    for arm,counts in COUNTS.items():
        vals=np.array(counts)/N; l=vals[:,0]; u=l+vals[:,1]
        for h in (1,2):
            for i in range(4,len(l)-h):
                lo=l[i-4:i+1]; hi=u[i-4:i+1]; mid=(lo+hi)/2
                preds={'strictpersist':clip(lo[-1]),'midpersist':clip(mid[-1]),'midmean5':clip(mid.mean()),'meanbounds_centre':centre(lo.mean(),hi.mean())}
                projections={}
                for d in DELTAS:
                    key='unrestricted' if d is None else f'delta_{d:g}'
                    L,U=project(lo,hi,h,d); nlp+=2
                    if d==0:
                        v=independent_quadratic(lo,hi,h)
                        maxdiff=max(maxdiff,float(np.max(np.abs(np.array(v)-[L,U])))); assert maxdiff<1e-8
                    if d is None: assert abs(L)<TOL and abs(U-1)<TOL
                    p=centre(L,U); maxkl=max(maxkl,abs(kl(L,p)-kl(U,p))); assert maxkl<1e-8
                    preds[key]=p; projections[key]=[L,U]
                rows.append(dict(arm=arm,origin=i*25,horizon=h*25,actual=[float(l[i+h]),float(u[i+h])],pred=preds,projection=projections))
    summary={}
    for arm in ('all',*COUNTS):
        for h in (25,50):
            rs=[r for r in rows if r['horizon']==h and (arm=='all' or r['arm']==arm)]
            s={'n':len(rs),'scores':{k:score(rs,k) for k in rs[0]['pred']},'projection':{}}
            for k in rs[0]['projection']:
                pairs=[(r['projection'][k],r['actual']) for r in rs]
                s['projection'][k]=dict(mean_width=float(np.mean([u-l for (l,u),_ in pairs])), disjoint=sum(u<a-TOL or l>b+TOL for (l,u),(a,b) in pairs), contains=sum(l<=a+TOL and u>=b-TOL for (l,u),(a,b) in pairs), strict_score_outside=sum(a<l-TOL or a>u+TOL for (l,u),(a,b) in pairs))
            summary[f'{arm}_{h}']=s
    return dict(source_ref='6816d2e2486864571ac80b87ada5f61912410657',source_blob='b4bb197ec30508b0493204a65f6aebcb11e7feb6',counts=COUNTS,protocol_commit='9c25dbe8e90f9b0f86444dd157e0f45356a28d32',rows=rows,summary=summary,verification=dict(lp_solves=nlp,independent_quadratic_max_abs_discrepancy=maxdiff,kl_endpoint_max_abs_discrepancy=maxkl))
if __name__=='__main__': print(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False))
