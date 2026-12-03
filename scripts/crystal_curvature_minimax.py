"""Score-blind bounded-curvature minimax audit, no benchmark scores.
Run: python crystal_curvature_minimax.py crystal_geometry_audit.json output.json
Units: 3000 logged steps, epsilon normalized to one, kappa=K/epsilon.
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
KAPPAS=[0,.05,.1,.25,.5,1,2,4]
def main(src,dst):
    raw=Path(src).read_bytes(); geo=json.loads(raw)['records']; out={};gap=err=0.
    for split,records in geo.items():
        rows=[]
        for r in records:
            t=(np.array(r['history'])-r['origin'])/3000; h=(r['destination']-r['origin'])/3000
            X=np.array([np.ones(len(t)),t,t*t/2]); m=np.array([0,h,h*h/2]); n=len(t)
            A=np.c_[X,-X,[0,0,1],[0,0,-1]]
            exact=linprog(np.ones(2*n),A_eq=A[:,:2*n],b_eq=m,bounds=(0,None),method='highs')
            assert exact.success
            cases=[]
            for k in KAPPAS:
                p=linprog(np.r_[np.ones(2*n),k,k],A_eq=A,b_eq=m,bounds=(0,None),method='highs')
                d=linprog(-m,A_ub=np.r_[X.T,-X.T],b_ub=np.ones(2*n),bounds=[(None,None),(None,None),(-k,k)],method='highs')
                assert p.success and d.success
                w=p.x[:n]-p.x[n:2*n]; bias=abs(m[2]-X[2]@w); radius=np.abs(w).sum()+k*bias
                gap=max(gap,abs(radius+d.fun),abs(p.fun-radius))
                err=max(err,float(np.max(abs(X[:2]@w-m[:2]))),max(0,float(np.max(abs(X.T@d.x))-1)),max(0,abs(d.x[2])-k))
                assert radius<=exact.fun+1e-8
                cases.append(dict(kappa=k,radius=float(radius),gain=float(np.abs(w).sum()),curvature_mismatch=float(bias),weights=w.tolist(),dual=d.x.tolist()))
            assert all(a['radius']<=b['radius']+1e-8 for a,b in zip(cases,cases[1:]))
            assert abs(cases[0]['radius']-2*h/(max(t)-min(t)))<1e-8
            rows.append(dict(origin=r['origin'],destination=r['destination'],h=float(h),unrestricted=float(exact.fun),cases=cases))
        out[split]=dict(rows=rows,summary=[dict(kappa=k,median=float(np.median([r['cases'][j]['radius'] for r in rows])),maximum=max(r['cases'][j]['radius'] for r in rows),exact_quadratic_count=sum(r['cases'][j]['curvature_mismatch']<1e-8 for r in rows)) for j,k in enumerate(KAPPAS)])
    assert max(gap,err)<1e-8
    result=dict(scope='conditional minimax geometry, no scores or empirical noise estimate',input_sha256=hashlib.sha256(raw).hexdigest(),max_duality_gap=gap,max_constraint_error=err,cohorts=out)
    Path(dst).write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({s:r['summary'] for s,r in out.items()},indent=2)); print('checks',gap,err)
if __name__=='__main__':main(*sys.argv[1:])
