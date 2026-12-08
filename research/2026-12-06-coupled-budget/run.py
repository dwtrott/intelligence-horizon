import json, numpy as np, torch as T
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from pathlib import Path
T.set_num_threads(1); T.use_deterministic_algorithms(True)
P=Path(__file__).resolve().parent
X,Y=load_digits(return_X_y=True); X=T.tensor(X.reshape(-1,8,8)/16,dtype=T.float32); Y=T.tensor(Y)
a,b=train_test_split(np.arange(len(Y)),test_size=.4,stratify=Y,random_state=6012); v,t=train_test_split(b,test_size=.5,stratify=Y[b],random_state=6012)
seeds=[101,103,107,109,113]; methods=['teacher','independent','sham','coupled']
class Net(nn.Module):
 def __init__(self,mode):
  super().__init__(); self.mode=mode; self.n=24 if mode=='teacher' else 14; self.k=1 if mode=='teacher' else 2
  self.r=nn.ModuleList([nn.RNNCell(8,self.n) for _ in range(self.k)]); self.o=nn.ModuleList([nn.Linear(self.n,10) for _ in range(self.k)])
  if mode in ('sham','coupled'):
   self.U=nn.Parameter(T.randn(2,self.n)*.15); self.V=nn.Parameter(T.randn(2,self.n)*.15)
 def weight(self):
  W=T.block_diag(*[r.weight_hh for r in self.r])
  if self.mode in ('sham','coupled'):
   n=self.n; A=[self.U[j,:,None]*self.V[j,None,:] for j in range(2)]
   W=W+(T.block_diag(*A) if self.mode=='sham' else T.cat([T.cat([T.zeros_like(A[0]),A[0]],1),T.cat([A[1],T.zeros_like(A[1])],1)],0))
  return W
 def forward(self,x,pulse=None,trace=False):
  W=self.weight(); h=x.new_zeros((len(x),self.n*self.k)); states=[]
  inp=nn.functional.linear(x,T.cat([r.weight_ih for r in self.r]),T.cat([r.bias_ih+r.bias_hh for r in self.r]))
  for s in range(8):
   if s==4 and pulse is not None: h=h+T.cat([pulse,T.zeros_like(pulse)],1)
   h=(inp[:,s]+h@W.T).tanh(); states.append(h)
  l=T.stack([o(q) for o,q in zip(self.o,h.split(self.n,1))]).mean(0)
  return (l,T.stack(states,dim=1)) if trace else l

def fit(mode,seed):
 T.manual_seed(seed); m=Net(mode); opt=T.optim.Adam(m.parameters(),lr=.005); rng=T.Generator().manual_seed(seed+1000); best=float('inf')
 for ep in range(30):
  for ids in T.tensor(a)[T.randperm(len(a),generator=rng)].split(64):
   loss=nn.functional.cross_entropy(m(X[ids]),Y[ids]); opt.zero_grad(); loss.backward(); opt.step()
  with T.no_grad(): val=nn.functional.cross_entropy(m(X[v]),Y[v]).item()
  if val<best: best=val; state={k:q.detach().clone() for k,q in m.state_dict().items()}
 m.load_state_dict(state); return m

def evalmodel(m):
 with T.no_grad():
  l,h=m(X[t],trace=True); acc=(l.argmax(1)==Y[t]).float().numpy(); ce=nn.functional.cross_entropy(l,Y[t],reduction='none').numpy(); W=m.weight().double(); J=(1-h[:,4:].double().square())[...,None]*W; rho=T.linalg.eigvals(J).abs().amax(-1).mean(1).numpy(); prod=J[:,3]@J[:,2]@J[:,1]@J[:,0]; gain=T.linalg.svdvals(prod)[:,0].numpy(); cross0=np.zeros(len(t)); crossT=cross0.copy()
  if m.k==2:
   pulse=T.randn((len(t),14),generator=T.Generator().manual_seed(900)); pulse=.1*pulse/pulse.norm(dim=1,keepdim=True); _,hp=m(X[t],pulse,True); _,hm=m(X[t],-pulse,True); resp=(hp-hm)/.2; cross0=resp[:,4,14:].norm(dim=1).numpy(); crossT=resp[:,-1,14:].norm(dim=1).numpy()
 return np.stack([acc,ce,rho,gain,cross0,crossT]).astype(float)
keys=['accuracy','ce','mean_rho','four_step_gain','cross_immediate','cross_final']; rows=[]; arrays={}
for seed in seeds:
 for mode in methods:
  m=fit(mode,seed); d=evalmodel(m); arrays[seed,mode]=d; n=m.n; k=m.k; mac=k*(7*n*n+74*n)+(28*n if mode in ('sham','coupled') else 0); rows.append(dict(seed=seed,method=mode,params=sum(p.numel() for p in m.parameters()),structured_cost=mac,**dict(zip(keys,d.mean(1).tolist())))); print(seed,mode,flush=True)
idx=np.random.default_rng(6012).integers(0,len(t),(2000,len(t))); out={'split':[len(a),len(v),len(t)],'rows':rows,'overall':{m:dict(zip(keys,np.mean([arrays[s,m] for s in seeds],axis=(0,2)).tolist())) for m in methods},'intervals':{}}
for m,b0 in [('coupled','sham'),('coupled','teacher'),('independent','teacher'),('sham','independent')]:
 d=np.mean([arrays[s,m]-arrays[s,b0] for s in seeds],axis=0); out['intervals'][m+'-'+b0]={k:[float(z.mean()),*np.quantile(z[idx].mean(1),[.025,.975]).tolist()] for k,z in zip(keys,d)}
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
