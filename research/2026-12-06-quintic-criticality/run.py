import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json, numpy as np, torch
from pathlib import Path
from scipy.linalg import eig, null_space
from scipy.optimize import root
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
X,y=load_wine(return_X_y=True); tr,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=42)
X=torch.tensor(StandardScaler().fit(X[tr]).transform(X),dtype=torch.float32); y=torch.tensor(y)
class Net(torch.nn.Module):
 def __init__(self):
  super().__init__(); self.W=torch.nn.Parameter(torch.randn(8,8)*.25); self.U=torch.nn.Linear(1,8); self.C=torch.nn.Linear(8,3)
 def forward(self,x):
  h=torch.zeros(len(x),8)
  for t in range(13): h=torch.tanh(h@self.W.T+self.U(x[:,t:t+1]))
  return self.C(h),h
scores=[]; branches=[]; forecasts=[]; errors=[]; weights=[]; methods=['persistence','history','common','additive','mixed']
for seed in range(71,83):
 torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=.025); best=np.inf
 for ep in range(100):
  opt.zero_grad(); loss=torch.nn.functional.cross_entropy(m(X[tr])[0],y[tr]); loss.backward(); opt.step()
  with torch.no_grad():
   val=float(torch.nn.functional.cross_entropy(m(X[va])[0],y[va]))
   if val<best: best=val; saved={k:t.clone() for k,t in m.state_dict().items()}; epoch=ep+1
 m.load_state_dict(saved)
 with torch.no_grad(): logits,H=m(X); H=H.numpy().astype(float); W=m.W.numpy().astype(float); acc=float((logits[te].argmax(1)==y[te]).float().mean())
 ev,lv,rv=eig(W,left=True,right=True); ix=np.argsort(-abs(ev)); j=ix[0]; gap=1-abs(ev[ix[1]])/abs(ev[j]); eligible=bool(abs(ev[j].imag)<1e-10 and ev[j].real>0 and gap>=.03)
 scores.append(dict(seed=seed,accuracy=acc,epoch=epoch,dominant=[ev[j].real,ev[j].imag],gap=gap,eligible=eligible)); weights.append(dict(seed=seed,W=W.tolist()))
 if not eligible: continue
 W=W/ev[j].real; v=rv[:,j].real; v=v/np.linalg.norm(v); w=lv[:,j].real; w=w/(w@v); P=np.eye(8)-np.outer(v,w); K=null_space(w[None,:]); h=K@np.linalg.solve(K.T@(np.eye(8)-W)@K,-K.T@P@(v**3)/3)
 c=w@(v**3)/3; co=np.sum(v**4)/3; q0=2*(w@(v**5))/15; q=q0-w@(v*v*(W@h)); scores[-1].update(c=c,orth_c=co,q=q,dual_q=q0,condition=np.linalg.norm(w))
 for s in [.005,.01,.02,.04,.08]:
  sol=root(lambda a: K.T@(P@np.tanh(W@(s*v+K@a))-K@a),K.T@h*s**3,tol=1e-11); yy=K@sol.x; residual=np.linalg.norm(P@np.tanh(W@(s*v+yy))-yy); assert residual<1e-10
  f=w@np.tanh(W@(s*v+yy))-s; dual=w@np.tanh(s*v)-s; lift=w@np.tanh(W@(s*v+s**3*h))-s
  branches.append(dict(seed=seed,s=s,residual=residual,full=f,dual=dual,lift=lift,dual_error=abs(f-dual),lift_error=abs(f-lift),quintic_error=abs(f+c*s**3-q*s**5)))
 # Black-box coordinate pulse identification, exploratory: no weight access in estimator.
 rng=np.random.default_rng(seed); trials=[]
 for noise in [0.,1e-5,1e-4]:
  for dose in [.005,.02,.08]:
   for rep in range(30):
    plus=np.tanh(dose*W)+rng.uniform(-noise,noise,W.shape); minus=np.tanh(-dose*W)+rng.uniform(-noise,noise,W.shape); est=(plus-minus)/(2*dose); gc=1/max(abs(np.linalg.eigvals(est))); trials.append(dict(noise=noise,dose=dose,gc=gc,wrong=int(sum((g>gc)!=(g>1) for g in [.95,.99,1.01,1.05]))))
 errors.append(dict(seed=seed,trials=trials))
 def panel(ids,gs,ds):
  p=H[ids]; p=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12); blocks=[(p,g,d) for g in gs for d in ds]; p=np.concatenate([b[0] for b in blocks]); g=np.repeat([b[1] for b in blocks],len(ids)); d=np.repeat([b[2] for b in blocks],len(ids)); Y=np.tanh(d[:,None]*g[:,None]*(p@W.T))/d[:,None]; return p,g,d,Y
 panels=[panel(tr,[.8,1,1.2],[.05,.15,.25]),panel(va,[.9,1.1],[.1,.2]),panel(te,[.95,1.05],[.04,.3])]; losses={k:[] for k in methods}; poly=PolynomialFeatures(3,include_bias=False)
 def feat(P,j,kind):
  p,g,d,_=P; a=p[:,j]; b=g[:,None]*p; own=poly.fit_transform(np.column_stack([a,g,d])); add=np.column_stack([own,b,b**2,b**3,d[:,None]**2*b**3]); return own if kind=='common' else add if kind=='additive' else np.column_stack([add,d[:,None]**2*poly.fit_transform(b)])
 for j in range(8):
  for kind in methods:
   def predict(P):
    if kind=='persistence': return P[0][:,j]
    if kind=='history': return np.full(len(P[0]),panels[0][3][:,j].mean())
    return mdl.predict(feat(P,j,kind))
   if kind not in ['persistence','history']:
    a,b=[feat(P,j,kind) for P in panels[:2]]; candidates=[Ridge(alpha=l).fit(a,panels[0][3][:,j]) for l in [1e-8,1e-5,.001,.1,1.]]; mdl=min(candidates,key=lambda t:np.mean((t.predict(b)-panels[1][3][:,j])**2))
   pred=[predict(P) for P in panels]; margin=lambda pr,P:(abs(pr)-abs(P[0][:,j]))[:,None]; label=lambda P:abs(P[3][:,j])>abs(P[0][:,j]); yy=label(panels[1]); cal=LogisticRegression(C=10).fit(margin(pred[1],panels[1]),yy) if len(np.unique(yy))==2 else None
   def prob(pr,P): return np.clip(cal.predict_proba(margin(pr,P))[:,1] if cal is not None else np.full(len(pr),(yy.sum()+.5)/(len(yy)+1)),1e-8,1-1e-8)
   T=panels[2]; pp=prob(pred[2],T); mutated=(*T[:3],T[3]+100); assert np.array_equal(pred[2],predict(mutated)) and np.array_equal(pp,prob(predict(mutated),mutated)); lab=label(T); ls=np.stack([(pred[2]-T[3][:,j])**2,(pp-lab)**2,-np.where(lab,np.log(pp),np.log1p(-pp))],axis=1); losses[kind].append(ls)
 for kind in methods:
  ls=np.mean(losses[kind],axis=0).reshape(4,len(te),3).mean(0); forecasts.append(dict(seed=seed,method=kind,metrics=ls.mean(0).tolist(),image_losses=ls.tolist()))
assert branches
means={k:np.mean([a['metrics'] for a in forecasts if a['method']==k],axis=0).tolist() for k in methods}; boot={}
for k in methods[:-1]:
 a=np.array([r['image_losses'] for r in forecasts if r['method']==k]); b=np.array([r['image_losses'] for r in forecasts if r['method']=='mixed']); delta=(a-b).mean(0); idx=np.random.default_rng(20261206).integers(len(te),size=(2000,len(te))); boot[k]=np.quantile(delta[idx].mean(1),[.025,.975],axis=0).tolist()
measurement=[]
for n in [0.,1e-5,1e-4]:
 for d in [.005,.02,.08]:
  a=[r for x in errors for r in x['trials'] if r['noise']==n and r['dose']==d]; measurement.append(dict(noise=n,dose=d,mae=np.mean([abs(r['gc']-1) for r in a]),wrong=sum(r['wrong'] for r in a),n=len(a)))
summary=dict(scores=scores,means=means,bootstrap=boot,measurement=measurement,branch_max_residual=max(r['residual'] for r in branches),per_seed_forecast=[{k:v for k,v in r.items() if k!='image_losses'} for r in forecasts],at_08=[r for r in branches if r['s']==.08])
(D/'results.json').write_text(json.dumps(dict(summary=summary,branches=branches,forecasts=forecasts,measurement_trials=errors,weights=weights,split=[tr.tolist(),va.tolist(),te.tolist()]),indent=2)); (D/'summary.json').write_text(json.dumps(summary,indent=2))
fig,ax=plt.subplots(1,2,figsize=(10,4))
for k in ['dual_error','lift_error','quintic_error']:
 s=np.array([.005,.01,.02,.04,.08]); ax[0].loglog(s,[np.mean([r[k] for r in branches if r['s']==t]) for t in s],marker='o',label=k)
ax[0].set(xlabel='Critical amplitude',ylabel='Mean absolute residual error'); ax[0].legend(fontsize=8); ax[1].bar(methods,[means[k][0] for k in methods]); ax[1].set_yscale('log'); ax[1].set_ylabel('Held-out response MSE'); ax[1].tick_params(axis='x',rotation=30); fig.tight_layout(); fig.savefig(D/'results.png',dpi=150); fig.savefig(D/'results.svg',metadata={'Date':None}); print(json.dumps(summary))
