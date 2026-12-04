"""Developmental seed-blocked bounded dynamics and synthetic order certificate.
Usage: python run.py AUTHENTICATED_SYNTAX_ZIP OUTPUT_DIRECTORY
"""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.special import expit,logit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
z=Path(sys.argv[1]);assert hashlib.sha256(z.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
panel=json.loads(zipfile.ZipFile(z).read('panel.json'))
a={(r['size'],r['seed'],r['step']):np.array(r['counts'])/1000 for r in panel}
steps=sorted({r['step'] for r in panel});sizes=[14,31,70];seeds=list(range(1,10));rows=[]
# Only fitting seeds and destination steps <= 100000 enter fits; test later destinations.
# Causal constant-origin-driver relaxation: p=y0+(1-exp(-dt/tau))*(sigmoid(Xb)-y0).
# tau fixed at 10000 steps, common across models; no tuning on test data.
for test in [[1,4,7],[2,5,8],[3,6,9]]:
 fold=[]
 for n in sizes:
  for s in seeds:
   for i in range(4,len(steps)-1):
    t=steps[i];dest=steps[i+1];h=np.array([a[n,s,v] for v in steps[i-4:i+1]])
    fold.append((n,s,t,dest,h[-1,0],h[:,0].mean(),a[n,s,dest][0],h[-1,1:],h[:,1:].mean(0)))
 tr=np.array([r[1] not in test and r[3]<=100000 for r in fold]);te=np.array([r[1] in test and r[3]>100000 for r in fold]);assert not np.any(tr&te)
 y=np.array([r[6] for r in fold]);y0=np.array([r[4] for r in fold]);hist=np.array([r[5] for r in fold]);w=-np.expm1(-np.array([r[3]-r[2] for r in fold])/10000)
 def std(x):return (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-12)
 x=std(np.array([[np.log(r[0]),np.log(r[2]),r[4],r[5]] for r in fold]));p=std(np.array([np.r_[r[7],r[8]] for r in fold]));base=np.column_stack([x]+[x[:,i]*x[:,j] for i in range(4) for j in range(i,4)]);add=np.column_stack([base,p,p*p]);inter=np.column_stack([add]+[p[:,i]*p[:,j] for i in range(6) for j in range(i+1,6) if i%3!=j%3]);pred={'persistence':y0,'historical':hist}
 for name,X in [('null',base),('additive',add),('interactions',inter)]:
  X=np.column_stack([np.ones(len(y)),X]);T=X[tr];v=y[tr];q=y0[tr];u=w[tr]
  def obj(b):
   e=expit(T@b);f=np.clip(q+u*(e-q),1e-9,1-1e-9);g=u*e*(1-e)*(f-v)/(f*(1-f));return np.mean(-v*np.log(f)-(1-v)*np.log1p(-f))+.05*(b[1:]@b[1:]),T.T@g/len(v)+.1*np.r_[0,b[1:]]
  fit=minimize(obj,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-10});assert np.max(np.abs(obj(fit.x)[1]))<1e-7
  pred[name]=y0+w*(expit(X@fit.x)-y0)
 for i in np.flatnonzero(te):rows.append(dict(size=fold[i][0],seed=fold[i][1],step=fold[i][2],dest=fold[i][3],y=float(y[i]),pred={k:float(v[i]) for k,v in pred.items()}))
assert len(rows)==108 and len({(r['size'],r['seed'],r['step']) for r in rows})==108
y=np.array([r['y'] for r in rows]);s=np.array([r['seed'] for r in rows]);metrics={};ll={}
for k in rows[0]['pred']:
 p=np.array([r['pred'][k] for r in rows]);ll[k]=-y*np.log(p)-(1-y)*np.log1p(-p);metrics[k]=[float(ll[k].mean()),float(np.mean(y*(1-p)**2+(1-y)*p**2)),float(np.mean(p-y))]
ix=np.random.default_rng(20261204).integers(0,9,(20000,9));contrasts={}
for u,v in [('persistence','null'),('null','additive'),('additive','interactions'),('null','interactions')]:
 d=ll[u]-ll[v];means=np.array([d[s==j].mean() for j in seeds]);contrasts[u+'-'+v]=[float(d.mean()),*np.quantile(means[ix].mean(1),[.025,.975]).tolist(),int(sum(means>0))]
# Synthetic same hidden transfer as previous frequency-response experiment.
H=block_diag(*[np.array([[-g,-w],[w,-g]]) for g,w in [(1,1.3),(1.4,2.6),(2,3.5),(3,.7)]]);C=np.array([1,0,.7,0,.4,0,.2,0]);B=np.array([1,-.5,.5,.4,-.3,.2,.1,.1]);I=np.eye(8)
def T(z):return B@np.linalg.solve(z*I-H,C)
# Distinct interlaced frequency sets, no adaptive selection.
s1=1j*np.linspace(-4,4,8);s2=1j*np.linspace(-3.5,4.5,8);den=s2[None,:]-s1[:,None];L=(np.array([T(z) for z in s1])[:,None]-np.array([T(z) for z in s2])[None,:])/den
sv=np.linalg.svd(L,compute_uv=False);factor=2*np.linalg.norm(1/den);eps=sv/factor
# Verify divided-difference factorization independently.
left=np.array([B@np.linalg.inv(z*I-H) for z in s1]);right=np.column_stack([np.linalg.solve(z*I-H,C) for z in s2]);assert np.max(np.abs(L-left@right))<1e-12
result=dict(metrics=metrics,contrasts=contrasts,n=len(rows),events=int(sum(y>=.75)),loewner=dict(singular_values=sv.tolist(),factor=float(factor),uniform_error_lower_bounds_by_order=eps.tolist(),frequencies_left=s1.imag.tolist(),frequencies_right=s2.imag.tolist()))
for name,obj in [('summary',result),('predictions',rows)]: (out/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
plt.rcParams['svg.hashsalt']='ih-rank';fig,ax=plt.subplots(figsize=(7,4));ax.semilogy(np.arange(8),eps,'o-');ax.set(xlabel='Reduced hidden order r',ylabel='Necessary uniform transfer error',title='Synthetic transfer: lower bound for order r');ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'order.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(result,sort_keys=True))
