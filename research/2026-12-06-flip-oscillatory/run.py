import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, json, hashlib, sys
from pathlib import Path
from scipy.linalg import eig
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
archive=Path(sys.argv[1]) if len(sys.argv)>1 else D/'inputs.json'
raw=archive.read_bytes(); a=json.loads(raw)
assert hashlib.sha256(raw).hexdigest() in ('bf787eb732ea3c2a09a5c24fc78eba3e6f454b7a114736180aebbb7df3b45a70','f66f40953f99b2f5f9032861080a57834c85592777600cbe00136d6809de1fef')
tr,va,te=map(np.array,a['split']); assert len(set(tr)&set(va)|set(tr)&set(te)|set(va)&set(te))==0
X=load_wine().data; X=StandardScaler().fit(X[tr]).transform(X)[:,:8]; X/=np.linalg.norm(X,axis=1,keepdims=True)
seeds=[75,76,77,80,81]; methods=['persistence','history','common','additive','mixed']; info=[]; sweeps=[]; losses={k:[] for k in methods}; losses['gain-only']=[]; records=[]
poly=PolynomialFeatures(3,include_bias=False)
def calibrate(X,y):
 if np.unique(y).size==1:
  p=(y.sum()+.5)/(len(y)+1)
  return lambda Z: np.full(len(Z),p)
 model=LogisticRegression(C=10).fit(X,y)
 return lambda Z:model.predict_proba(Z)[:,1]
for item in a['weights']:
 seed=item['seed']
 if seed not in seeds: continue
 W=np.array(item['W']); W/=max(abs(np.linalg.eigvals(W))); ev,lv,rv=eig(W,left=True,right=True); j=np.argmax(abs(ev));
 if ev[j].imag< -1e-8: j=np.argmin(abs(ev-ev[j].conjugate()))
 lam=ev[j]; q=rv[:,j]; l=lv[:,j].conj(); l=l/(l@q); flip=abs(lam.imag)<1e-8; assert (lam.real<0 if flip else lam.imag>0)
 if flip:
  V=q.real[:,None]; P=l.real[None,:]; k=1; others=np.delete(ev,j); resonance=None
 else:
  V=np.column_stack([2*q.real,-2*q.imag]); P=np.stack([l.real,l.imag]); k=2; others=np.delete(ev,[j,np.argmin(abs(ev-lam.conjugate()))]); resonance=float(min(abs(lam**i-1) for i in range(1,5)))
 Po=np.linalg.pinv(V); gap=float(1-max(abs(others))); assert gap>1e-6 and (flip or resonance>1e-5)
 assert np.linalg.norm(P@V-np.eye(k))<1e-10
 def cubic(R):
  if flip: return float((R@q.real**3)[0]/3)
  return float(np.real((R[0]+1j*R[1])@(q*abs(q)**2)))
 c=cubic(P); co=cubic(Po); info.append(dict(seed=seed,kind='flip' if flip else 'complex',gap=gap,angle=float(np.angle(lam)),resonance=resonance,c=c,orth_c=co,dual_condition=float(np.linalg.norm(P,2)),intertwining=float(np.linalg.norm(P@W-(P@W@V)@P))))
 for g in [.98,.995,1.005,1.02]:
  for name,R in [('full',None),('orthogonal',Po),('dual',P)]:
   z=np.zeros(k); z[0]=.05; x=V@z; values=[]
   for t in range(4000):
    if R is None: x=np.tanh(g*W@x); z=P@x
    else: z=R@np.tanh(g*W@V@z)
    if t>=3000: values.append(np.linalg.norm(z))
   assert np.isfinite(values).all()
   sweeps.append(dict(seed=seed,gain=g,method=name,mean=float(np.mean(values)),std=float(np.std(values)),normal=float(np.sqrt((g-1)/(co if name=='orthogonal' else c))) if g>1 and (co if name=='orthogonal' else c)>0 else None))
 def panel(ids,gs,ds):
  p=np.tile(X[ids],(len(gs)*len(ds),1)); g=np.repeat([g for g in gs for d in ds],len(ids)); d=np.repeat([d for g in gs for d in ds],len(ids)); x=p*d[:,None]; initial=x.copy(); one=np.tanh(g[:,None]*(x@W.T)); x=one.copy()
  for _ in range(19): x=np.tanh(g[:,None]*(x@W.T))
  return p,g,d,one/d[:,None],np.linalg.norm(x,axis=1)>np.linalg.norm(initial,axis=1)
 panels=[panel(tr,[.96,1.04],[.04,.12]),panel(va,[.98,1.02],[.08,.16]),panel(te,[.99,1.01],[.06,.20])]
 def feat(T,j,m):
  p,g,d=T[:3]; b=g[:,None]*p; own=poly.fit_transform(np.column_stack([p[:,j],g,d])); add=np.column_stack([own,b,b**2,b**3,d[:,None]**2*b**3]); return own if m=='common' else add if m=='additive' else np.column_stack([add,d[:,None]**2*poly.fit_transform(b)])
 for m in methods:
  models=[]
  if m not in ['persistence','history']:
   for j in range(8):
    f,v=[feat(T,j,m) for T in panels[:2]]; candidates=[Ridge(alpha=l,solver='svd').fit(f,panels[0][3][:,j]) for l in [1e-8,1e-5,.001,.1,1.]]; models.append(min(candidates,key=lambda mod:np.mean((mod.predict(v)-panels[1][3][:,j])**2)))
  def predict(T):
   if m=='persistence': return T[0]
   if m=='history': return np.broadcast_to(panels[0][3].mean(0),T[0].shape)
   return np.column_stack([mod.predict(feat(T,j,m)) for j,mod in enumerate(models)])
  def cf(T): return np.column_stack([np.linalg.norm(predict(T),axis=1),T[1]])
  cal=calibrate(cf(panels[1]),panels[1][4])
  T=panels[2]; pred=predict(T); prob=cal(cf(T)); mutant=(*T[:3],T[3]+100,~T[4]); assert np.array_equal(pred,predict(mutant)) and np.array_equal(prob,cal(cf(mutant))); prob=np.clip(prob,1e-9,1-1e-9); y=T[4]; L=np.stack([np.mean((pred-T[3])**2,axis=1),(prob-y)**2,-np.where(y,np.log(prob),np.log1p(-prob))],axis=1); losses[m].append(L.reshape(4,len(te),3).mean(0)); records.append(dict(seed=seed,method=m,metrics=L.mean(0).tolist()))
 cal=calibrate(panels[1][1][:,None],panels[1][4]); T=panels[2]; prob=cal(T[1][:,None]); y=T[4]; L=np.stack([np.zeros(len(y)),(prob-y)**2,-np.where(y,np.log(prob),np.log1p(-prob))],axis=1); losses['gain-only'].append(L.reshape(4,len(te),3).mean(0)); records.append(dict(seed=seed,method='gain-only',metrics=[None,*L.mean(0)[1:].tolist()]))
means={k:np.mean(v,axis=(0,1)).tolist() for k,v in losses.items()}; means['gain-only'][0]=None
idx=np.random.default_rng(20261206).integers(len(te),size=(2000,len(te))); boot={}
for k in losses:
 if k=='mixed':continue
 delta=(np.array(losses[k])-np.array(losses['mixed'])).mean(0); b=np.quantile(delta[idx].mean(1),[.025,.975],axis=0).tolist()
 if k=='gain-only': b[0][0]=b[1][0]=None
 boot[k]=b
out=dict(parent_archive_sha256=hashlib.sha256(raw).hexdigest(),modes=info,sweeps=sweeps,means=means,bootstrap=boot,per_seed=records)
(D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
fig,ax=plt.subplots(1,2,figsize=(11,4));
for i in info:
 r=[v for v in sweeps if v['seed']==i['seed'] and v['method']=='full']; ax[0].plot([v['gain'] for v in r],[v['mean'] for v in r],marker='o',label=str(i['seed'])+' '+i['kind'])
ax[0].axvline(1,ls='--',color='k');ax[0].set(xlabel='Normalized gain',ylabel='Late critical-coordinate amplitude');ax[0].legend(fontsize=8)
ax[1].bar(methods,[means[m][0] for m in methods]);ax[1].set_yscale('log');ax[1].set_ylabel('Held-out one-step MSE');ax[1].tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(D/'results.png',dpi=160);fig.savefig(D/'results.svg',metadata={'Date':None});print(json.dumps(dict(modes=info,means=means,bootstrap=boot)))
