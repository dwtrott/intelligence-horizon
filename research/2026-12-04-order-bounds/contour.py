"""Continuous-contour margin test for synthetic frozen systems (float64)."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
H=block_diag(*[np.array([[-g,-w],[w,-g]]) for g,w in [(1,1.3),(1.4,2.6),(2,3.5),(3,.7)]])
C=np.array([1,0,.7,0,.4,0,.2,0]);B=np.array([1,-.5,.5,.4,-.3,.2,.1,.1]);I=np.eye(8)
v=np.linalg.solve(-H,C);w=np.linalg.solve(1.3j*I-H,C);Q=np.linalg.qr(np.column_stack([v,w.real,w.imag]))[0]
Hr=Q.T@H@Q;Br=B@Q;Cr=Q.T@C;gamma=.999999;assert np.linalg.eigvalsh((Hr+Hr.T)/2).max()<-gamma
vertices=[-5j,5-5j,5+5j,5j,-5j];h=.005
zs=np.concatenate([np.linspace(s,t,round(abs(t-s)/(2*h))+1)[:-1] for s,t in zip(vertices,vertices[1:])]);a=np.linalg.norm(B)*np.linalg.norm(C)/gamma**2;correction=(1+3*a)*h
records=[]
for A in [-1.,0.,-.28]:
 K=np.block([[np.array([[A]]),B[None,:]],[C[:,None],H]]);Kr=np.block([[np.array([[A]]),Br[None,:]],[Cr[:,None],Hr]])
 assert max(np.linalg.norm(K,2),np.linalg.norm(Kr,2))<5
 margins=[];actual=[]
 for z in zs:
  M=z*I-H;xr=Q@np.linalg.solve(Q.T@M@Q,Cr);dr=z-A-B@xr;bound=np.linalg.norm(B)*np.linalg.norm(C-M@xr)/(z.real+gamma)
  margins.append(abs(dr)-bound);actual.append(abs(dr)-abs(B@(np.linalg.solve(M,C)-xr)))
 margin=float(min(margins));counts=[int(sum(np.linalg.eigvals(k).real>0)) for k in (K,Kr)];passed=margin>correction+1e-10
 if passed:assert counts[0]==counts[1]
 records.append(dict(A=A,points=len(zs),minimum_sample_margin=margin,minimum_exact_error_margin=float(min(actual)),mesh_correction=float(correction),continuous_margin=margin-float(correction),passed=bool(passed),direct_counts=counts))
assert records[0]['passed'] and records[1]['passed'] and not records[2]['passed']
Path(sys.argv[1]).write_text(json.dumps(records,indent=2,sort_keys=True)+'\n');print(json.dumps(records))
