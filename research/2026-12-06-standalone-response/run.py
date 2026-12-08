import json,csv
from pathlib import Path
import numpy as np
import torch as T
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
T.set_num_threads(1); T.use_deterministic_algorithms(True)
X,Y=load_digits(return_X_y=True); X=T.tensor(X.reshape(-1,8,8)/16,dtype=T.float32); Y=T.tensor(Y)
a,b=train_test_split(np.arange(len(Y)),test_size=.4,stratify=Y,random_state=827); v,t=train_test_split(b,test_size=.5,stratify=Y[b],random_state=827)
class RNN(nn.Module):
 def __init__(self,n):
  super().__init__(); self.r=nn.RNN(8,n,batch_first=True); self.o=nn.Linear(n,10)
 def forward(self,x): return self.o(self.r(x)[0])
class Projected(nn.Module):
 def __init__(self,m,Q):
  super().__init__(); self.A=nn.Parameter(m.r.weight_hh_l0.detach()@Q); self.U=nn.Parameter(m.r.weight_ih_l0.detach().clone()); self.b=nn.Parameter((m.r.bias_hh_l0+m.r.bias_ih_l0).detach()); self.B=nn.Parameter(Q.T.clone()); self.C=nn.Parameter(m.o.weight.detach()@Q); self.c=nn.Parameter(m.o.bias.detach().clone())
 def forward(self,x):
  z=x.new_zeros(len(x),8); out=[]
  for j in range(8):
   z=T.tanh(x[:,j]@self.U.T+self.b+(z@self.A.T if j else 0))@self.B.T; out.append(z@self.C.T+self.c)
  return T.stack(out,1)
def center(x): return x-x.mean(-1,keepdim=True)
def basis(m):
 with T.no_grad():
  h=m.r(X[a])[0].double().numpy(); W=m.r.weight_hh_l0.double().numpy(); C=center(m.o.weight.T).T.double().numpy()
 J=(1-h[:,1:,:,None]**2)*W[None,None]; G=np.zeros((24,24))
 for s in range(8):
  phi=np.broadcast_to(np.eye(24),(len(h),24,24)).copy()
  for k in range(s,min(8,s+4)):
   if k>s: phi=J[:,k-1]@phi
   L=C@phi; G+=np.einsum('nki,nkj->ij',L,L)/(len(h)*min(4,8-s))
 H=h.reshape(-1,24).T@h.reshape(-1,24); return T.tensor(np.linalg.eigh(G/np.trace(G)+H/np.trace(H))[1][:,-8:].copy(),dtype=T.float32)
def pulse(x,s,g):
 p=T.randn((len(x),8),generator=g); p=.25*p/p.norm(dim=1,keepdim=True); xp=x.clone(); xm=x.clone(); xp[:,s]+=p; xm[:,s]-=p; return xp,xm
def train_teacher(seed):
 T.manual_seed(seed); m=RNN(24); opt=T.optim.Adam(m.parameters(),lr=.005)
 for _ in range(30):
  for ids in T.tensor(a)[T.randperm(len(a))].split(64):
   opt.zero_grad(); nn.functional.cross_entropy(m(X[ids])[:,-1],Y[ids]).backward(); opt.step()
 return m
rows=[]; per={}
for seed in [71,83,97]:
 teacher=train_teacher(seed); Q=basis(teacher)
 with T.no_grad(): ta=(teacher(X[t])[:,-1].argmax(1)==Y[t]).numpy(); target_train=teacher(X[a])
 test=[]
 for s in [2,4]:
  xp,xm=pulse(X[t],s,T.Generator().manual_seed(900+s))
  with T.no_grad(): tr=center(teacher(xp)-teacher(xm))[:,s:]/.5
  test.append((s,xp,xm,tr))
 for arch in ['projected8','width12']:
  for obj in ['paired','odd']:
   T.manual_seed(seed+100); m=Projected(teacher,Q) if arch=='projected8' else RNN(12); opt=T.optim.Adam(m.parameters(),lr=.005); g=T.Generator().manual_seed(seed+200); best=float('inf')
   for ep in range(20):
    for ii in T.randperm(len(a),generator=g).split(64):
     ids=a[ii.numpy()]; x=X[ids]; s=[1,3][ep%2]; xp,xm=pulse(x,s,g)
     with T.no_grad(): tp=teacher(xp); tm=teacher(xm)
     clean=m(x); e1=center(m(xp)-tp)[:,s:]; e2=center(m(xm)-tm)[:,s:]; odd=(e1-e2)/2; even=(e1+e2)/2
     loss=nn.functional.cross_entropy(clean[:,-1],Y[ids])+.2*center(clean-target_train[ii])[:,-1].square().mean()+odd.square().mean()+(even.square().mean() if obj=='paired' else 0)
     opt.zero_grad(); loss.backward(); opt.step()
    with T.no_grad(): vl=nn.functional.cross_entropy(m(X[v])[:,-1],Y[v]).item()
    if vl<best: best=vl; best_ep=ep+1; state={k:q.detach().clone() for k,q in m.state_dict().items()}
   m.load_state_dict(state)
   with T.no_grad():
    ac=(m(X[t])[:,-1].argmax(1)==Y[t]).numpy(); ll=[]; ee=[]; amp=[]
    for s,xp,xm,tr in test:
     sr=center(m(xp)-m(xm))[:,s:]/.5; ll.append((sr-tr).square().mean((1,2)).numpy()); ev=tr[:,-1].norm(dim=1)>tr[:,0].norm(dim=1); sev=sr[:,-1].norm(dim=1)>sr[:,0].norm(dim=1); ee.append((ev!=sev).numpy()); amp.append(ev.numpy())
   d=np.mean(ll,axis=0); e=np.mean(ee,axis=0); per[(seed,arch,obj)]=(d,e,ac.astype(float),ta.astype(float)); rows.append(dict(seed=seed,arch=arch,objective=obj,epoch=best_ep,mse=float(d.mean()),event_error=float(e.mean()),accuracy=float(ac.mean()),teacher_accuracy=float(ta.mean()),event_prevalence=float(np.mean(amp))))
   print(rows[-1],flush=True)
ci={}; idx=np.random.default_rng(789).integers(0,len(t),(2000,len(t)))
for arch in ['projected8','width12']:
 for k,key in enumerate(['mse','event_error','accuracy']):
  d=np.mean([per[(s,arch,'paired')][k]-per[(s,arch,'odd')][k] for s in [71,83,97]],axis=0); ci[arch+'_'+key]=[float(d.mean()),*np.quantile(d[idx].mean(1),[.025,.975]).tolist()]
 for obj in ['paired','odd']:
  d=np.mean([per[(s,arch,obj)][2]-per[(s,arch,obj)][3] for s in [71,83,97]],axis=0); ci[arch+'_'+obj+'_minus_teacher_accuracy']=[float(d.mean()),*np.quantile(d[idx].mean(1),[.025,.975]).tolist()]
out=dict(rows=rows,paired_minus_odd=ci,split=[len(a),len(v),len(t)])
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(ci),flush=True)
with (P/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
fig,ax=plt.subplots(1,3,figsize=(11,3.6))
for j,k in enumerate(['mse','event_error','accuracy']):
 for i,arch in enumerate(['projected8','width12']):
  for z,obj in enumerate(['paired','odd']):
   vals=[r[k] for r in rows if r['arch']==arch and r['objective']==obj]; x=i+(z-.5)*.28; ax[j].bar(x,np.mean(vals),width=.25,label=obj if i==0 else None); ax[j].scatter([x]*3,vals,color='black',s=10,zorder=3)
 ax[j].set_xticks([0,1],['Projected 8','Width 12']); ax[j].set_ylabel({'mse':'Signed readout MSE','event_error':'Amplification event error','accuracy':'Clean accuracy'}[k]); ax[j].legend()
fig.tight_layout(); fig.savefig(P/'results.svg',metadata={'Date':None}); fig.savefig(P/'results.png')
