import json, numpy as np, torch
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.special import ndtr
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
def basis(Z):
 _,V=np.linalg.eigh(Z.T@Z/len(Z)); return V[:,::-1]
def pulse_data(net,ids,phases,amp,split,seed):
 with torch.no_grad(): h=net.r(X[ids])[0].numpy().astype(float)
 W=net.r.weight_hh_l0.detach().numpy().astype(float); U=net.r.weight_ih_l0.detach().numpy().astype(float); b=(net.r.bias_hh_l0+net.r.bias_ih_l0).detach().numpy().astype(float)
 inputs=X[ids].numpy().astype(float); out=[]
 for s in phases:
  rng=np.random.default_rng(np.random.SeedSequence([seed,split,s])); p=rng.normal(size=(len(ids),24)); p/=np.linalg.norm(p,axis=1,keepdims=True)
  plus=h[:,s-1]+amp*p; minus=h[:,s-1]-amp*p; z=p.copy(); true=[p]; linear=[p]; gains=[]
  for k in range(s,s+3):
   drive=inputs[:,k]@U.T+b; plus=np.tanh(plus@W.T+drive); minus=np.tanh(minus@W.T+drive)
   gain=1-h[:,k]**2; z=(z@W.T)*gain; true.append((plus-minus)/(2*amp)); linear.append(z); gains.append(gain)
  out.append(dict(s=s,p=p,true=np.array(true),linear=np.array(linear),gains=gains,h=h,inputs=inputs,W=W))
 return out
def reduced(row,B,r,mode):
 s=row['s']; W=row['W']; get=lambda i:B[0][:,:r] if mode=='fixed' else B[(i-1)%8+1 if mode=='adaptive' else i%8+1][:,:r]
 Q=get(s); z=(row['p']@Q)@Q.T; out=[]
 for k,g in enumerate(row['gains'],1):
  Q=get(s+k); z=((z@W.T)*g@Q)@Q.T; out.append(z)
 return np.array(out)
def score(pred,truth,C):
 e=pred-truth; return np.mean(e**2,axis=-1),np.mean((e@C.T)**2,axis=-1),((np.linalg.norm(pred,axis=-1)>1)!=(np.linalg.norm(truth,axis=-1)>1)).astype(float)
def features(row):
 s=row['s']; p=row['p']; h=row['h']; x=row['inputs']; c=np.column_stack([h[:,s-1],h[:,s],x[:,s],p[:,1],np.full(len(p),s/8)])
 base=np.column_stack([c,c*c,c*p[:,1,None]]); add=np.column_stack([base,p]); full=np.column_stack([add,p*p,p*h[:,s-1],p*h[:,s],p*p[:,1,None]])
 return [base,add,full]
rows=[]; forecasts=[]; primary=[]; f_losses=[]; rng=np.random.default_rng(1834); ampvals=[.05,.10]
for seed in [71,83,97]:
 torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.005)
 for ep in range(30):
  for ids in torch.tensor(a)[torch.randperm(len(a))].split(64):
   opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(X[ids]),Y[ids]); loss.backward(); opt.step()
 tr=pulse_data(net,a,[1,3,5],.05,1,seed); va=pulse_data(net,v,[1,3,5],.05,2,seed)
 C=net.o.weight.detach().numpy().astype(float); C-=C.mean(axis=0)
 buckets={i:[] for i in range(1,9)}
 for row in tr:
  for k,z in enumerate(row['true']): buckets[row['s']+k].append(z)
 B={i:basis(np.concatenate(z)) for i,z in buckets.items()}; B[0]=basis(np.concatenate([z for zz in buckets.values() for z in zz])); hist=np.mean([z['true'][1:].mean(axis=1) for z in tr],axis=0)
 # learned first-step target-unit forecasts; common comparator is predictive, not a structural intervention null
 train_y=np.concatenate([z['true'][1,:,1] for z in tr]); val_y=np.concatenate([z['true'][1,:,1] for z in va]); train_p=np.concatenate([z['p'][:,1] for z in tr]); val_p=np.concatenate([z['p'][:,1] for z in va]); threshold=float(np.quantile(np.abs(train_y-train_p),.9)); fits=[]
 for j in range(3):
  F=np.concatenate([features(z)[j] for z in tr]); V=np.concatenate([features(z)[j] for z in va]); sc=StandardScaler().fit(F); F=sc.transform(F); V=sc.transform(V)
  ms=[Ridge(alpha=k,solver='svd').fit(F,train_y) for k in [.1,1,10,100]]; m=min(ms,key=lambda m:np.mean((m.predict(V)-val_y)**2)); fits.append((sc,m))
 def forecast(z): return [z['p'][:,1],np.full(len(z['p']),train_y.mean())]+[m.predict(sc.transform(f)) for f,(sc,m) in zip(features(z),fits)]
 val_preds=np.concatenate([np.array(forecast(z)) for z in va],axis=1); sig=np.maximum(1e-8,np.sqrt(np.mean((val_preds-val_y)**2,axis=1)))
 for amp in ampvals:
  te=pulse_data(net,t,[2,4],amp,3,seed); accum={}; f_acc=[]
  for z in te:
   truth=z['true'][1:]; preds={'full_linear':z['linear'][1:],'persistence':np.repeat(z['p'][None],3,axis=0),'history':np.broadcast_to(hist[:,None,:],truth.shape)}
   for r in [4,8,12]:
    for mode in ['fixed','adaptive','shuffled']: preds[f'{mode}_{r}']=reduced(z,B,r,mode)
   for name,pred in preds.items(): accum.setdefault(name,[]).append(score(pred,truth,C))
   py=np.array(forecast(z)); yy=truth[0,:,1]; pp=z['p'][:,1]; event=np.abs(yy-pp)>threshold; mu=py-pp; pr=np.clip(ndtr((-threshold-mu)/sig[:,None])+ndtr((mu-threshold)/sig[:,None]),1e-6,1-1e-6)
   f_acc.append(np.array([(py-yy)**2,(pr-event)**2,-(event*np.log(pr)+(~event)*np.log(1-pr))]))
  for name,ss in accum.items():
   vals=np.array(ss); rows.append(dict(seed=seed,amp=amp,method=name,hidden_mse=float(vals[:,0].mean()),logit_mse=float(vals[:,1].mean()),growth_error=float(vals[:,2].mean())))
  if amp==.05:
   primary.append((np.array(accum['fixed_8'])[:,0]-np.array(accum['adaptive_8'])[:,0]).mean(axis=(0,1)))
   f_losses.append(np.array(f_acc).mean(axis=0)[0,2]-np.array(f_acc).mean(axis=0)[0,4])
  for j,name in enumerate(['persistence','history','common','additive','nonlinear']):
   ff=np.array(f_acc)[:,:,j,:]; forecasts.append(dict(seed=seed,amp=amp,method=name,mse=float(ff[:,0].mean()),brier=float(ff[:,1].mean()),logloss=float(ff[:,2].mean())))
def ci(arr):
 p=np.mean(arr,axis=0); boot=p[rng.integers(0,len(p),(2000,len(p)))].mean(axis=1); return [float(p.mean()),*np.quantile(boot,[.025,.975]).tolist()]
out=dict(split=[len(a),len(v),len(t)],rows=rows,forecasts=forecasts,primary_ci=ci(primary),forecast_ci=ci(f_losses),teacher_primary=[float(z.mean()) for z in primary]); (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
fig,ax=plt.subplots(1,2,figsize=(10,4));
for mode in ['fixed','adaptive','shuffled']:
 ax[0].plot([4,8,12],[np.mean([z['hidden_mse'] for z in rows if z['amp']==.05 and z['method']==f'{mode}_{r}']) for r in [4,8,12]],'o-',label=mode)
ax[0].set(xlabel='Reduced dimension',ylabel='Hidden response MSE'); ax[0].legend(); names=['persistence','history','common','additive','nonlinear']; ax[1].bar(names,[np.mean([z['mse'] for z in forecasts if z['amp']==.05 and z['method']==n]) for n in names]); ax[1].set_yscale('log'); ax[1].tick_params(axis='x',rotation=30); ax[1].set_ylabel('First-step unit-1 forecast MSE'); fig.tight_layout(); fig.savefig(P/'results.svg',metadata={'Date':None}); fig.savefig(P/'results.png'); print(json.dumps(out))
