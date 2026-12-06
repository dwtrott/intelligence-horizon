import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, torch, json, csv
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from scipy.optimize import root
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
X,y=load_wine(return_X_y=True); tr,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=42)
X=StandardScaler().fit(X[tr]).transform(X); X=torch.tensor(X,dtype=torch.float32); y=torch.tensor(y)
class Net(torch.nn.Module):
 def __init__(self):
  super().__init__(); self.S=torch.nn.Parameter(torch.randn(12,12)*.13); self.U=torch.nn.Linear(1,12); self.C=torch.nn.Linear(12,3)
 def forward(self,x):
  h=torch.zeros(len(x),12); states=[]; W=self.S@self.S.T
  for t in range(13):
   h=torch.tanh(h@W+self.U(x[:,t:t+1])); states.append(h)
  return self.C(h),torch.stack(states,1)
rows=[]; scores=[]; forecasts=[]; boot={}; gains=[.8,.9,.95,.99,1.01,1.02,1.05,1.1,1.2]; methods=['persistence','history','common','additive','nonlinear']
for seed in [71,83,97]:
 torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=.025); best=float('inf')
 for epoch in range(60):
  opt.zero_grad(); loss=torch.nn.functional.cross_entropy(m(X[tr])[0],y[tr]); loss.backward(); opt.step()
  with torch.no_grad():
   v=float(torch.nn.functional.cross_entropy(m(X[va])[0],y[va]))
   if v<best: best=v; saved={k:t.clone() for k,t in m.state_dict().items()}; be=epoch+1
 m.load_state_dict(saved)
 with torch.no_grad():
  logits,H=m(X); H=H.numpy().astype(float); W=(m.S.double()@m.S.double().T).numpy(); acc=float((logits[te].argmax(1)==y[te]).float().mean())
 lam,V=np.linalg.eigh(W); W=W/lam[-1]; v=V[:,-1]; gap=1-lam[-2]/lam[-1]; c=np.sum(v**4)/3
 T=H[tr].reshape(-1,12); T=T-T.mean(0); _,_,VT=np.linalg.svd(T,full_matrices=False); bases={'full':np.eye(12)}
 for r in [2,4]:
  bases[f'pca{r}']=VT[:r].T; Z=T-(T@v)[:,None]*v; _,_,ZV=np.linalg.svd(Z,full_matrices=False); bases[f'critical{r}']=np.column_stack([v,ZV[:r-1].T])
 for name,Q in bases.items():
  A=Q.T@W@Q; ev,E=np.linalg.eigh(A); direction=E[:,-1]; threshold=1/ev[-1]
  for g in gains:
   rho=g*ev[-1]; z=np.zeros(Q.shape[1]);
   if rho>1:
    start=direction*np.sqrt((rho-1)/max(np.sum((Q@direction)**4)/3,1e-12)); z=start
    for _ in range(4000): z=Q.T@np.tanh(g*W@Q@z)
    sol=root(lambda z: Q.T@np.tanh(g*W@Q@z)-z,z,tol=1e-11); z=sol.x if np.linalg.norm(sol.fun)<1e-9 else z
   f=np.tanh(g*W@Q@z); residual=np.linalg.norm(Q.T@f-z); jr=Q.T@((1-f*f)[:,None]*(g*W@Q)); branchrho=max(abs(np.linalg.eigvals(jr))); amp=abs(v@Q@z)
   rows.append(dict(seed=seed,method=name,gain=g,threshold=threshold,rho=rho,amplitude=amp,residual=residual,branchrho=float(branchrho),cubic_ratio=amp/np.sqrt((g-1)/c) if g>1 else 0.))
 scores.append(dict(seed=seed,accuracy=acc,epoch=be,gap=gap,c=c,lambda_max=lam[-1]))
 # Direction derived solely from each image's clean teacher state; distinct examples and gains.
 def panel(ids,gs):
  p=H[ids,-1]; p=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12); p=np.tile(p,(len(gs),1)); g=np.repeat(gs,len(ids)); Y=np.tanh(.2*g[:,None]*(p@W.T))/.2
  return p,g,Y,np.tile(ids,len(gs))
 P=[panel(tr,[.8,.95,1.05,1.2]),panel(va,[.9,1.1]),panel(te,[.99,1.01,1.02])]; out={k:[] for k in methods}
 for j in range(12):
  def feat(p,g,kind):
   a=p[:,j]; own=np.column_stack([a,g,a*a,a**3,g*g,a*g,a*g*g,a*a*g]); cross=p*g[:,None]
   if kind=='common': return own
   if kind=='additive': return np.column_stack([own,p,cross])
   return np.column_stack([own,p,cross,cross**3,cross[:,:,None].__mul__(cross[:,None,:]).reshape(len(p),-1)])
  for kind in methods:
   pred=[]
   if kind=='persistence': pred=[p[:,j] for p,g,Y,ids in P]
   elif kind=='history': pred=[np.full(len(p),P[0][2][:,j].mean()) for p,g,Y,ids in P]
   else:
    F=[feat(p,g,kind) for p,g,Y,ids in P]; target=P[0][2][:,j]; val=P[1][2][:,j]; candidates=[Ridge(alpha=a).fit(F[0],target) for a in [1e-6,1e-4,.01,1.]]; mdl=min(candidates,key=lambda m:np.mean((m.predict(F[1])-val)**2)); pred=[mdl.predict(f) for f in F]
   # Calibration on validation only, with all methods treated alike.
   margins=[(abs(pr)-abs(p[:,j]))[:,None] for pr,(p,g,Y,ids) in zip(pred,P)]; labels=[abs(Y[:,j])>abs(p[:,j]) for p,g,Y,ids in P]; yy=labels[1]; prob=LogisticRegression(C=10).fit(margins[1],yy).predict_proba(margins[2])[:,1] if len(np.unique(yy))==2 else np.full(len(labels[2]),(yy.sum()+.5)/(len(yy)+1)); err=(pred[2]-P[2][2][:,j])**2; brier=(prob-labels[2])**2; prob=np.clip(prob,1e-8,1-1e-8); log=-np.where(labels[2],np.log(prob),np.log1p(-prob)); out[kind].append(np.stack([err,brier,log],axis=1))
 for kind in methods:
  losses=np.mean(out[kind],axis=0).reshape(3,len(te),3).mean(0); forecasts.append(dict(seed=seed,method=kind,metrics=losses.mean(0).tolist(),image_losses=losses.tolist()))
for kind in ['common','additive','history','persistence']:
 a=np.array([r['image_losses'] for r in forecasts if r['method']==kind]); b=np.array([r['image_losses'] for r in forecasts if r['method']=='nonlinear']); delta=(a-b).mean(0); idx=np.random.default_rng(20261206).integers(len(te),size=(2000,len(te))); boot[kind]={'mean':delta.mean(0).tolist(),'interval':np.quantile(delta[idx].mean(1),[.025,.975],axis=0).tolist()}
assert max(r['residual'] for r in rows)<1e-8
assert all(abs(r['threshold']-1)<1e-10 for r in rows if r['method'].startswith('critical'))
result=dict(scores=scores,branches=rows,forecasts=forecasts,bootstrap=boot,split=dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist()))
(D/'results.json').write_text(json.dumps(result,indent=2));
with (D/'branches.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
fig,ax=plt.subplots(1,2,figsize=(10,4)); colors=dict(full='black',pca2='#D55E00',pca4='#E69F00',critical2='#0072B2',critical4='#009E73')
for name in colors:
 a=np.array([[r['gain'],r['amplitude'],r['rho']] for r in rows if r['method']==name]).reshape(3,9,3).mean(0); ax[0].plot(a[:,0],a[:,1],marker='o',label=name,color=colors[name]); ax[1].plot(a[:,0],a[:,2],marker='o',label=name,color=colors[name])
for a in ax: a.axvline(1,color='gray',ls=':'); a.set_xlabel('Relative recurrent gain'); a.legend(fontsize=8)
ax[0].set_ylabel('Mean absolute critical-mode amplitude'); ax[1].set_ylabel('Mean origin spectral radius'); ax[1].axhline(1,color='gray',ls='--'); fig.tight_layout(); fig.savefig(D/'results.png',dpi=180); fig.savefig(D/'results.svg',metadata={'Date':None}); print(json.dumps({'scores':scores,'thresholds':{k:[r['threshold'] for r in rows if r['method']==k and r['gain']==.8] for k in colors},'forecast_means':{k:np.mean([r['metrics'] for r in forecasts if r['method']==k],axis=0).tolist() for k in methods},'bootstrap':boot,'max_residual':max(r['residual'] for r in rows),'near_cubic_ratios':[(r['seed'],r['method'],r['cubic_ratio']) for r in rows if r['gain']==1.01]},indent=2))
