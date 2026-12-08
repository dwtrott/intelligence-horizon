import numpy as np, torch, json
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.special import ndtr
import matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
x,y=load_digits(return_X_y=True); x=torch.tensor(x.reshape(-1,8,8)/16,dtype=torch.float32); y=torch.tensor(y)
a,b=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=613)
v,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=613)
class Net(torch.nn.Module):
 def __init__(self):
  super().__init__(); self.r=torch.nn.RNN(8,24,batch_first=True); self.o=torch.nn.Linear(24,10)
 def forward(self,x): return self.o(self.r(x)[0][:,-1])
 def step(self,h,z): return torch.tanh(h@self.r.weight_hh_l0.T+z@self.r.weight_ih_l0.T+self.r.bias_hh_l0+self.r.bias_ih_l0)
@torch.no_grad()
def measure(net,phase):
 h=net.r(x[:,:phase])[0][:,-1]; p=h.clone(); q=h.clone(); p[:,0]=(p[:,0]+.1).clamp(-1,1); q[:,0]=(q[:,0]-.1).clamp(-1,1)
 p=net.step(p,x[:,phase]); q=net.step(q,x[:,phase]); z=(p-q)/2; h1=net.step(h,x[:,phase]); target=(net.step(p,x[:,phase+1])-net.step(q,x[:,phase+1]))[:,1]/2
 c=torch.cat([h,h1,x[:,phase],x[:,phase+1],z[:,1:2]],1).numpy(); z=z.numpy(); target=target.numpy(); own=z[:,1]
 # flexible nonlinear marginal common driver; interactions with own response allowed
 base=np.column_stack([c,c*c,c*own[:,None]]); add=np.column_stack([base,z]); full=np.column_stack([add,z*z,z*h1.numpy(),z*own[:,None]])
 return [base,add,full],own,target,float(np.mean(np.abs(z[t,1]))),float(np.max(np.abs(z[t,1])))
NAMES=['persistence','history','common','additive','nonlinear']; rows=[]; losses={k:[] for k in ['same','shifted']}; rng=np.random.default_rng(992)
for seed in [71,83,97]:
 torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.005)
 for ep in range(30):
  for ids in torch.tensor(a)[torch.randperm(len(a))].split(64):
   opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(x[ids]),y[ids]); loss.backward(); opt.step()
 f,o,d,_,_=measure(net,2); threshold=float(np.quantile(np.abs(d[a]-o[a]),.9)); fits=[]
 for F in f:
  sc=StandardScaler().fit(F[a]); Z=sc.transform(F); candidates=[Ridge(alpha=k).fit(Z[a],d[a]) for k in [.01,.1,1,10,100]]; m=min(candidates,key=lambda m:np.mean((m.predict(Z[v])-d[v])**2)); fits.append((sc,m))
 def pred(F,O): return [O,np.full(len(O),d[a].mean())]+[m.predict(sc.transform(j)) for j,(sc,m) in zip(F,fits)]
 val=pred(f,o); sd=[max(1e-8,float(np.sqrt(np.mean((p[v]-d[v])**2)))) for p in val]
 for name,phase in [('same',2),('shifted',4)]:
  F,O,D,mean,maxi=measure(net,phase); pp=pred(F,O); event=np.abs(D[t]-O[t])>threshold; err=[]; metrics=[]
  for p,s in zip(pp,sd):
   e=(p[t]-D[t])**2; mu=p[t]-O[t]; prob=np.clip(ndtr((-threshold-mu)/s)+ndtr((mu-threshold)/s),1e-6,1-1e-6); err.append(e); metrics.append([float(e.mean()),float(np.mean((prob-event)**2)),float(-np.mean(event*np.log(prob)+(~event)*np.log(1-prob)))])
  losses[name].append(err); rows.append(dict(seed=seed,condition=name,accuracy=float((net(x[t]).argmax(1)==y[t]).float().mean()),cross_mean=mean,cross_max=maxi,threshold=threshold,events=int(event.sum()),metrics=metrics,alpha=[m.alpha for _,m in fits]))
summary={}
for name,ls in losses.items():
 L=np.array(ls); diff=L[:,2]-L[:,4]; by=diff.mean(axis=0); boot=by[rng.integers(0,len(t),(2000,len(t)))].mean(axis=1); summary[name]=dict(metrics=np.mean([r['metrics'] for r in rows if r['condition']==name],axis=0).tolist(),common_minus_nonlinear_ci=np.quantile(boot,[.025,.975]).tolist(),teacher_differences=diff.mean(axis=1).tolist())
# phase-adapted kernel: stable eigenvector of BA, transport by A
A=np.array([[.6,1],[0,.6]]); B=A.T; eig,V=np.linalg.eigh(B@A); k=V[:,0]; k1=A@k; k1/=np.linalg.norm(k1); p=np.array([-k[1],k[0]]); q=np.array([-k1[1],k1[0]]); r=q@A@p; s=p@B@q
math=dict(eigenvalues=eig.tolist(),phase_residuals=[float(np.linalg.norm(q@A-r*p)),float(np.linalg.norm(p@B-s*q))],quotient_multiplier=float(r*s),discarded_multiplier=float(eig[0]))
out=dict(n=[len(a),len(v),len(t)],names=NAMES,rows=rows,summary=summary,math=math); (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
fig,ax=plt.subplots(1,2,figsize=(10,4));
for i,name in enumerate(['same','shifted']): ax[0].bar(np.arange(5)+(i-.5)*.35,np.array(summary[name]['metrics'])[:,0],.35,label=name)
ax[0].set_xticks(range(5),NAMES,rotation=25); ax[0].set_ylabel('Hidden response MSE'); ax[0].legend(); ax[1].bar(['discarded','retained'],eig); ax[1].axhline(1,ls='--'); ax[1].set_ylabel('Period multiplier'); fig.tight_layout(); fig.savefig(P/'results.svg',metadata={'Date':None}); fig.savefig(P/'results.png'); print(json.dumps(out))
