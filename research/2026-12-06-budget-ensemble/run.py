import json
from pathlib import Path
import numpy as np
import torch as T
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
P=Path(__file__).resolve().parent
T.set_num_threads(1); T.use_deterministic_algorithms(True)
X,Y=load_digits(return_X_y=True); X=T.tensor(X.reshape(-1,8,8)/16,dtype=T.float32); Y=T.tensor(Y)
a,b=train_test_split(np.arange(len(Y)),test_size=.4,stratify=Y,random_state=6012); v,t=train_test_split(b,test_size=.5,stratify=Y[b],random_state=6012)
class Net(nn.Module):
 def __init__(self,n):
  super().__init__(); self.r=nn.RNN(8,n,batch_first=True); self.o=nn.Linear(n,10)
 def forward(self,x): return self.o(self.r(x)[0][:,-1])
def center(x): return x-x.mean(-1,keepdim=True)
def fit(n,seed,teacher=None):
 T.manual_seed(seed); m=Net(n); opt=T.optim.Adam(m.parameters(),lr=.005); rng=T.Generator().manual_seed(seed+1000); best=float('inf')
 for ep in range(30):
  for ids in T.tensor(a)[T.randperm(len(a),generator=rng)].split(64):
   pred=m(X[ids]); loss=nn.functional.cross_entropy(pred,Y[ids])
   if teacher is not None:
    with T.no_grad(): target=teacher(X[ids])
    loss=loss+.2*center(pred-target).square().mean()
   opt.zero_grad(); loss.backward(); opt.step()
  with T.no_grad(): val=nn.functional.cross_entropy(m(X[v]),Y[v]).item()
  if val<best: best=val; state={k:q.detach().clone() for k,q in m.state_dict().items()}
 m.load_state_dict(state); return m
pulses=[]
for s in [2,4]:
 p=T.randn((len(t),8),generator=T.Generator().manual_seed(900+s)); p=.25*p/p.norm(dim=1,keepdim=True); xp=X[t].clone(); xm=X[t].clone(); xp[:,s]+=p; xm[:,s]-=p; pulses.append((xp,xm))
def logits(models,x): return T.stack([m(x) for m in models]).mean(0)
def measure(models,teacher):
 with T.no_grad():
  l=logits(models,X[t]); prob=l.softmax(1); y=nn.functional.one_hot(Y[t],10); loss=nn.functional.cross_entropy(l,Y[t],reduction='none'); acc=(l.argmax(1)==Y[t]).float(); brier=(prob-y).square().sum(1); errors=[]; events=[]
  for xp,xm in pulses:
   r=center(logits(models,xp)-logits(models,xm))/.5; q=center(teacher(xp)-teacher(xm))/.5; errors.append((r-q).square().mean(1)); events.append(((r.norm(dim=1)>.5)!=(q.norm(dim=1)>.5)).float())
 return np.stack([acc.numpy(),loss.numpy(),brier.numpy(),T.stack(errors).mean(0).numpy(),T.stack(events).mean(0).numpy()]).astype(float)
keys=['accuracy','logloss','brier','response_mse','event_error']; rows=[]; all_data={}
for seed in [101,103,107]:
 teacher=fit(24,seed); models={'teacher':[teacher]}
 for obj in ['supervised','distilled']:
  pair=[fit(15,seed*10+j,teacher if obj=='distilled' else None) for j in [1,2]]; models[obj+'_single1']=[pair[0]]; models[obj+'_single2']=[pair[1]]; models[obj+'_ensemble']=pair
 for name,ms in models.items():
  data=measure(ms,teacher); all_data[(seed,name)]=data; n=24 if name=='teacher' else 15; count=len(ms); rows.append(dict(seed=seed,method=name,parameters=sum(p.numel() for m in ms for p in m.parameters()),macs=count*(7*n*n+74*n),activations=count*8*n,**dict(zip(keys,data.mean(1).tolist()))))
 print(seed,flush=True)
methods=list(models); overall={m:dict(zip(keys,np.mean([all_data[s,m] for s in [101,103,107]],axis=(0,2)).tolist())) for m in methods}; idx=np.random.default_rng(6012).integers(0,len(t),(2000,len(t))); ci={}
for m in ['supervised_ensemble','distilled_ensemble']:
 for base in ['teacher', 'supervised_ensemble' if m=='distilled_ensemble' else 'supervised_single1']:
  d=np.mean([all_data[s,m]-all_data[s,base] for s in [101,103,107]],axis=0); ci[m+'-minus-'+base]={k:[float(z.mean()),*np.quantile(z[idx].mean(1),[.025,.975]).tolist()] for k,z in zip(keys,d)}
out=dict(split=[len(a),len(v),len(t)],rows=rows,overall=overall,intervals=ci)
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
