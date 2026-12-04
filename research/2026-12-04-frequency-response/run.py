import sys,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.linalg import block_diag
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
z=Path(sys.argv[1]);assert hashlib.sha256(z.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
panel=json.loads(zipfile.ZipFile(z).read('panel.json'))
a={(r['size'],r['seed'],r['step']):np.array(r['counts'])/1000 for r in panel}
steps=sorted({r['step'] for r in panel});seeds=list(range(1,10));sizes=[14,31,70];rows=[]
def loss(y,p):
 p=np.clip(p,1e-6,1-1e-6);return -y*np.log(p)-(1-y)*np.log1p(-p)
for test in [[1,4,7],[2,5,8],[3,6,9]]:
 train=[s for s in seeds if s not in test];fold=[]
 for n in sizes:
  for s in seeds:
   peers=[j for j in train if j!=s]
   for i in range(4,len(steps)-1):
    hist=steps[i-4:i+1];dest=steps[i+1];h=np.array([a[n,s,t] for t in hist]);res=h-np.array([np.mean([a[n,j,t] for j in peers],0) for t in hist]);offset=np.mean([a[n,j,dest][0] for j in peers]);fold.append((n,s,steps[i],a[n,s,dest][0],offset,h[-1,0],h[:,0].mean(),[res[-1,0],res[:,0].mean(),np.log(dest-steps[i])],np.r_[res[-1,1:],res[:,1:].mean(0)]))
 tr=np.array([r[1] in train for r in fold]);te=~tr;y=np.array([r[3] for r in fold]);off=np.array([r[4] for r in fold]);o=logit(off)
 def std(x):return (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-12)
 x=std(np.array([r[7] for r in fold]));p=std(np.array([r[8] for r in fold]));base=np.column_stack([x]+[x[:,i]*x[:,j] for i in range(3) for j in range(i,3)]);add=np.column_stack([base,p,p*p]);inter=np.column_stack([add]+[p[:,i]*p[:,j] for i in range(6) for j in range(i+1,6) if i%3!=j%3]);pred={'peer':off,'persistence':np.array([r[5] for r in fold]),'historical':np.array([r[6] for r in fold])}
 for name,X in [('null',base),('additive',add),('interactions',inter)]:
  X=np.column_stack([np.ones(len(y)),X]);T=X[tr];v=y[tr];offset=o[tr]
  def obj(b):
   z=offset+T@b;return np.mean(np.logaddexp(0,z)-v*z)+.05*(b[1:]@b[1:]),T.T@(expit(z)-v)/len(v)+.1*np.r_[0,b[1:]]
  fit=minimize(obj,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-10});assert np.max(np.abs(obj(fit.x)[1]))<1e-7
  pred[name]=expit(o+X@fit.x)
 for i in np.flatnonzero(te):rows.append(dict(size=fold[i][0],seed=fold[i][1],step=fold[i][2],y=float(y[i]),pred={k:float(v[i]) for k,v in pred.items()}))
assert len(rows)==270 and len({(r['size'],r['seed'],r['step']) for r in rows})==270
y=np.array([r['y'] for r in rows]);s=np.array([r['seed'] for r in rows]);metrics={};ll={}
for k in rows[0]['pred']:
 p=np.array([r['pred'][k] for r in rows]);ll[k]=loss(y,p);metrics[k]=[float(ll[k].mean()),float(np.mean(y*(1-p)**2+(1-y)*p**2)),float(np.mean(p-y))]
ix=np.random.default_rng(20261204).integers(0,9,(20000,9));contrasts={}
for u,v in [('peer','null'),('null','additive'),('additive','interactions'),('null','interactions')]:
 d=ll[u]-ll[v];means=np.array([d[s==j].mean() for j in seeds]);contrasts[u+'-'+v]=[float(d.mean()),*np.quantile(means[ix].mean(1),[.025,.975]).tolist(),int(sum(means>0))]
# Synthetic transfer response, independent of benchmark observations.
H=block_diag(*[np.array([[-g,-w],[w,-g]]) for g,w in [(1,1.3),(1.4,2.6),(2,3.5),(3,0.7)]]);C=np.array([1,0,.7,0,.4,0,.2,0]);B=np.array([1,-.5,.5,.4,-.3,.2,.1,.1]);I=np.eye(8);omega=1.3
v=np.linalg.solve(-H,C);v2=np.linalg.solve(-H,v);v3=np.linalg.solve(-H,v2);w=np.linalg.solve(1j*omega*I-H,C)
V=[np.linalg.qr(np.column_stack(t))[0] for t in [(v,v2,v3),(v,w.real,w.imag)]];freq=np.linspace(0,4,401);series=[]
for Q in V:
 Hr=Q.T@H@Q;assert np.linalg.eigvalsh((Hr+Hr.T)/2).max()<=-1+1e-12
 errors=[];bounds=[]
 for f in freq:
  M=1j*f*I-H;xh=Q@np.linalg.solve(Q.T@M@Q,Q.T@C);full=np.linalg.solve(M,C);errors.append(abs(B@(full-xh)));bounds.append(np.linalg.norm(B)*np.linalg.norm(C-M@xh))
 assert max(np.array(errors)-bounds)<1e-12
 series.append(dict(errors=errors,bounds=bounds,rank=Q.shape[1]))
assert series[1]['errors'][130]<1e-12 and max(q['errors'][0] for q in series)<1e-12
result=dict(metrics=metrics,contrasts=contrasts,n=len(rows),events=int(sum(y>=.75)),transfer=[dict(max_error=max(q['errors']),error_at_1_3=q['errors'][130],max_bound=max(q['bounds'])) for q in series])
for name,obj in [('summary',result),('predictions',rows),('frequency',dict(freq=freq.tolist(),series=series))]:(out/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(7,4));
for q,label in zip(series,['DC + two moments','DC + 1.3 rad/time']):ax.semilogy(freq,np.maximum(q['errors'],1e-16),label=label)
ax.set(xlabel='Frequency (rad/time)',ylabel='Absolute transfer error',title='Equal-order hidden-mode reductions (synthetic)');ax.legend();fig.tight_layout();plt.rcParams['svg.hashsalt']='ih';fig.savefig(out/'transfer.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(result,sort_keys=True))
