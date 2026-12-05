import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import root
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
v=np.array([2.,1.])/np.sqrt(5);coef=60/17
rows=[]
for d in np.geomspace(1e-6,.45,81):
    k=.75+d;A=np.array([[.5,0],[k,.5]]);B=A.T
    def P(x):return np.tanh(B@np.tanh(A@x))
    f=root(lambda x:P(x)-x,np.sqrt(coef*d)*v,tol=1e-11);p=f.x;res=np.linalg.norm(P(p)-p);assert min(p)>0 and res<1e-10
    J=np.diag(1-P(p)**2)@B@np.diag(1-np.tanh(A@p)**2)@A
    r=max(abs(np.linalg.eigvals(J)));assert r<1 and np.all(J@p<p)
    rows.append(dict(k=float(k),delta=float(d),point=p.tolist(),norm=float(np.linalg.norm(p)),asymptotic=float(np.sqrt(coef*d)),ratio=float(np.linalg.norm(p)/np.sqrt(coef*d)),radius=float(r),residual=float(res)))
assert abs(rows[0]['ratio']-1)<1e-5
(out/'branch.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
plt.rcParams['svg.hashsalt']='ih-branch';fig,ax=plt.subplots(1,2,figsize=(9,3.8));d=[r['delta'] for r in rows];ax[0].loglog(d,[r['norm'] for r in rows],label='Positive fixed point');ax[0].loglog(d,[r['asymptotic'] for r in rows],'--',label='sqrt(60 delta / 17)');ax[0].set(xlabel='k - 0.75',ylabel='Fixed-point norm',title='Critical amplitude');ax[0].legend();ax[1].semilogx(d,[r['radius'] for r in rows]);ax[1].axhline(1,ls='--',color='gray');ax[1].set(xlabel='k - 0.75',ylabel='Spectral radius at branch',title='Local stability of positive branch');fig.tight_layout();fig.savefig(out/'branch.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(dict(first=rows[0],last=rows[-1],max_residual=max(r['residual'] for r in rows)),indent=2))
