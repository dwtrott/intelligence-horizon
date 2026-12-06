import json
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
X,Y=load_digits(return_X_y=True); X=torch.tensor(X.reshape(-1,8,8)/16,dtype=torch.float32); Y=torch.tensor(Y)
a,b=train_test_split(np.arange(len(Y)),test_size=.4,stratify=Y,random_state=827)
v,t=train_test_split(b,test_size=.5,stratify=Y[b],random_state=827)
class Net(torch.nn.Module):
 def __init__(self):
  super().__init__(); self.r=torch.nn.RNN(8,24,batch_first=True); self.o=torch.nn.Linear(24,10)
 def forward(self,x): return self.o(self.r(x)[0][:,-1])
def eig(G):
 return np.linalg.eigh(G)[1][:,::-1]
def cov(Z): return Z.T@Z/len(Z)
def unit(n,seed):
 z=np.random.default_rng(seed).normal(size=(n,24)); return z/np.linalg.norm(z,axis=1,keepdims=True)
def hiddens(net,ids):
 with torch.no_grad(): return net.r(X[ids])[0].numpy().astype(float)
def matrices(h,W,C):
 # Jacobian from state after row j to state after row j+1.
 J=(1-h[:,1:,:,None]**2)*W[None,None,:,:]; G=[]
 for s in range(8):
  phi=np.broadcast_to(np.eye(24),(len(h),24,24)).copy(); gram=np.zeros((24,24))
  for k in range(s,min(s+4,8)):
   if k>s: phi=J[:,k-1]@phi
   L=C@phi; gram+=np.einsum('nki,nkj->ij',L,L)/len(h)
  G.append(gram/(min(s+4,8)-s))
 return J,np.array(G)
def make_bases(h,J,G,seed):
 # Match training-origin pulse PCA to preceding milestone; phase 0 through 7.
 buckets=[[] for _ in range(8)]
 for s in [0,2,4]:
  p=unit(len(h),[seed,s,1]); buckets[s].append(p)
  for k in range(s,s+3):
   p=np.einsum('nij,nj->ni',J[:,k],p); buckets[k+1].append(p)
 pca=np.array([cov(np.concatenate(z)) for z in buckets]); clean=np.array([cov(h[:,s]) for s in range(8)])
 # Normalize trace for fixed equal mixture of clean state and observability.
 mix=clean/np.trace(clean,axis1=1,axis2=2)[:,None,None]+G/np.trace(G,axis1=1,axis2=2)[:,None,None]
 return {name:np.array([eig(q) for q in A]) for name,A in [('pca',pca),('gram',G),('clean',clean),('mix',mix)]}|{'fixed_gram':np.repeat(eig(G.mean(axis=0))[None],8,axis=0),'fixed_pca':np.repeat(eig(pca.mean(axis=0))[None],8,axis=0)}
def proj(p,Q): return (p@Q)@Q.T
def eval_response(h,J,W,U,b,C,ids,B,seed,r):
 losses={}; amp=.05; inputs=X[ids].numpy(); Q=B[:,:,:r]
 for s in [1,3]:
  p=unit(len(ids),[seed,s,3]); plus=h[:,s]+amp*p; minus=h[:,s]-amp*p; exact=p.copy(); q=proj(p,Q[s]); initial=q.copy(); out=[]
  for k in range(s,s+3):
   drive=inputs[:,k+1]@U.T+b; plus=np.tanh(plus@W.T+drive); minus=np.tanh(minus@W.T+drive); target=(plus-minus)/(2*amp)
   exact=np.einsum('nij,nj->ni',J[:,k],exact); initial=np.einsum('nij,nj->ni',J[:,k],initial); q=proj(np.einsum('nij,nj->ni',J[:,k],q),Q[k+1])
   out.append(np.array([np.mean(((q-target)@C.T)**2,axis=1),np.mean(((initial-target)@C.T)**2,axis=1),np.mean((q-target)**2,axis=1),((np.linalg.norm(q,axis=1)>1)!=(np.linalg.norm(target,axis=1)>1)),np.mean(((exact-target)@C.T)**2,axis=1)]))
  losses[s]=np.mean(out,axis=0)
 return np.mean(list(losses.values()),axis=0)
def standalone(ids,W,U,b,C0,c0,B,r):
 # No clean teacher states/Jacobians at evaluation: full nonlinear lift/project cell with precomputed WQ.
 Q=B[:,:,:r]; x=X[ids].numpy(); z=np.zeros((len(ids),r))
 for s in range(8):
  z=np.tanh((z@(W@Q[max(0,s-1)]).T if s else 0)+x[:,s]@U.T+b)@Q[s]
 pred=z@(C0@Q[-1]).T+c0
 return (pred.argmax(axis=1)==Y[ids].numpy()).astype(float)
rows=[]; diffs={}; checks=[]; rng=np.random.default_rng(4109)
for seed in [71,83,97]:
 torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.005)
 for ep in range(30):
  for ids in torch.tensor(a)[torch.randperm(len(a))].split(64):
   opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(X[ids]),Y[ids]); loss.backward(); opt.step()
 W=net.r.weight_hh_l0.detach().numpy().astype(float); U=net.r.weight_ih_l0.detach().numpy().astype(float); b0=(net.r.bias_hh_l0+net.r.bias_ih_l0).detach().numpy().astype(float); C0=net.o.weight.detach().numpy().astype(float); c0=net.o.bias.detach().numpy().astype(float); C=C0-C0.mean(axis=0)
 h=hiddens(net,a); J,G=matrices(h,W,C); B=make_bases(h,J,G,seed); ht=hiddens(net,t); Jt,_=matrices(ht,W,C)
 with torch.no_grad(): acc=(net(X[t]).argmax(1)==Y[t]).numpy().astype(float)
 for r in [4,8,12]:
  per={}
  for name,basis in B.items():
   l=eval_response(ht,Jt,W,U,b0,C,t,basis,seed,r); sacc=standalone(t,W,U,b0,C0,c0,basis,r); per[name]=l
   rows.append(dict(seed=seed,rank=r,method=name,readout_mse=float(l[0].mean()),initial_only_mse=float(l[1].mean()),hidden_mse=float(l[2].mean()),event_error=float(l[3].mean()),full_mse=float(l[4].mean()),standalone_accuracy=float(sacc.mean()),teacher_accuracy=float(acc.mean())))
  if r==8:
   for name in ['gram','fixed_gram','mix']:
    diffs.setdefault(name,[]).append(per['pca'][0]-per[name][0])
   # Verify exact optimal initial projection on training average Gramian.
   for s in range(8):
    Q=B['gram'][s,:,:r]; tail=np.linalg.eigvalsh(G[s])[:-r].sum(); checks.append(abs(np.trace(G[s])-np.trace(Q.T@G[s]@Q)-tail))
ci={}
for name,z in diffs.items():
 d=np.mean(z,axis=0); boot=d[rng.integers(0,len(d),(2000,len(d)))].mean(axis=1); ci[name]=[float(d.mean()),*np.quantile(boot,[.025,.975]).tolist()]
out=dict(rows=rows,rank8_pca_minus=ci,max_gram_tail_identity_error=float(max(checks)),split=[len(a),len(v),len(t)])
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
import csv
with (P/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
fig,ax=plt.subplots(1,2,figsize=(10,4))
for name in B:
 for j,key in enumerate(['readout_mse','standalone_accuracy']):
  ax[j].plot([4,8,12],[np.mean([z[key] for z in rows if z['rank']==r and z['method']==name]) for r in [4,8,12]],'o-',label=name)
ax[0].set(xlabel='Reduced rank',ylabel='Readout response MSE'); ax[1].set(xlabel='Reduced rank',ylabel='Standalone clean accuracy'); ax[1].axhline(np.mean([z['teacher_accuracy'] for z in rows]),ls='--',color='gray',label='teacher'); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(P/'results.svg',metadata={'Date':None}); fig.savefig(P/'results.png')
print(json.dumps({**out,'rows':[]},indent=2))
for r in [4,8,12]:
 for name in B:
  rr=[z for z in rows if z['rank']==r and z['method']==name]; print(r,name,*[round(np.mean([z[k] for z in rr]),8) for k in ['readout_mse','initial_only_mse','hidden_mse','event_error','standalone_accuracy','teacher_accuracy']])
