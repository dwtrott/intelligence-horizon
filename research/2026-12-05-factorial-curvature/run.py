import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
X,y=load_breast_cancer(return_X_y=True)
tr,rest=train_test_split(np.arange(len(y)),test_size=.30,random_state=20261206,stratify=y)
va,te=train_test_split(rest,test_size=.5,random_state=20261206,stratify=y[rest])
X=torch.tensor(StandardScaler().fit(X[tr]).transform(X).reshape(-1,6,5),dtype=torch.float32); y=torch.tensor(y)
MODES=['base','odd','mixed','even']; TS=[71,83,97]; SS=[17,29]; AMP=.5
class Net(nn.Module):
    def __init__(self,h):
        super().__init__(); self.r=nn.RNN(5,h,batch_first=True); self.o=nn.Linear(h,2)
    def forward(self,x): return self.o(self.r(x)[0])
def center(z): return z-z.mean(-1,keepdim=True)
def arms(x,row,seed,unseen=False):
    g=torch.Generator().manual_seed(seed); n=len(x); p=torch.zeros_like(x); q=p.clone(); idx=torch.arange(n)
    if unseen: i=torch.full((n,),3); j=torch.full((n,),4)
    else:
        i=torch.randint(0,3,(n,),generator=g); j=(i+torch.randint(1,3,(n,),generator=g))%3
    p[idx,row,i]=AMP*(2*torch.randint(0,2,(n,),generator=g)-1); q[idx,row,j]=AMP*(2*torch.randint(0,2,(n,),generator=g)-1)
    return torch.cat([x+p+q,x+p-q,x-p+q,x-p-q],0)
def contrast(z,clean,row):
    a,b,c,d=center(z[:,row:]).chunk(4); z0=center(clean[:,row:]); return torch.stack([(a+b-c-d)/(4*AMP),(a-b+c-d)/(4*AMP)]), (a-b-c+d)/(4*AMP**2), ((a+b+c+d)/4-z0)/AMP**2
def fit(seed,teacher=None,mode='base'):
    torch.manual_seed(seed); m=Net(32 if teacher is None else 16); opt=torch.optim.Adam(m.parameters(),lr=.003); g=torch.Generator().manual_seed(seed+1000)
    for ep in range(35):
        for ix in torch.randperm(len(tr),generator=g).split(64):
            i=tr[ix.numpy()]; x=X[i]; z=m(x); loss=F.cross_entropy(z[:,-1],y[i])
            if teacher is not None:
                xa=arms(x,1,seed*100000+ep*100+int(ix[0])); za=m(xa)
                with torch.no_grad(): t0=teacher(x); ta=teacher(xa)
                loss+=.1*F.mse_loss(center(z[:,-1]),center(t0[:,-1])); s=contrast(za,z,1); t=contrast(ta,t0,1); o,k,e=[F.mse_loss(a,b) for a,b in zip(s,t)]
                if mode=='odd': loss+=o
                if mode=='mixed': loss+=.5*(o+k)
                if mode=='even': loss+=.5*(o+e)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
def main():
    rows=[]; teachers=[]; per={}; x=X[te]; yy=y[te]; rng=np.random.default_rng(121); boot=rng.integers(0,len(te),(2000,len(te)))
    for ts in TS:
        t=fit(ts); teachers.append(dict(seed=ts,accuracy=float((t(x)[:,-1].argmax(-1)==yy).float().mean())))
        for mode in MODES:
            ms=[fit(ss,t,mode) for ss in SS]
            with torch.no_grad():
                logits=torch.stack([m(x)[:,-1] for m in ms]); acc=(logits.argmax(-1)==yy).float().mean(1)
                for label,row,unseen in [('shifted_seen',3,False),('shifted_unseen',3,True)]:
                    xa=arms(x,row,900+row,unseen); tc=contrast(t(xa),t(x),row); sc=[contrast(m(xa),m(x),row) for m in ms]; errs=[torch.stack([s[k]-tc[k] for s in sc]) for k in range(3)]; odd=errs[0].mean(0).square().mean((0,2,3)); mix=errs[1].mean(0).square().mean((1,2)); even=errs[2].mean(0).square().mean((1,2)); per[ts,mode,label]=mix.numpy()
                    rows.append(dict(teacher=ts,mode=mode,condition=label,odd_mse=float(odd.mean()),mixed_mse=float(mix.mean()),even_mse=float(even.mean()),seed_mixed_mse=errs[1].square().mean((1,2,3)).tolist(),seed_accuracy=acc.tolist(),ensemble_accuracy=float((logits.mean(0).argmax(-1)==yy).float().mean())))
        print('teacher complete',ts,flush=True)
    agg={}; sensitivity={}
    for label in ['shifted_seen','shifted_unseen']:
        agg[label]={m:{k:float(np.mean([v[k] for v in rows if v['mode']==m and v['condition']==label])) for k in ['odd_mse','mixed_mse','even_mse','ensemble_accuracy']} for m in MODES}
        sensitivity[label]={}
        for m in ['base','odd','even']:
            dif=np.stack([per[ts,m,label]-per[ts,'mixed',label] for ts in TS]); d=dif.mean(0); sensitivity[label][m]=dict(mean=float(d.mean()),teacher=dif.mean(1).tolist(),conditional_example_bootstrap=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),delete_teacher=[float(np.delete(dif,i,axis=0).mean()) for i in range(len(TS))])
    switch=[]
    for a in [.3,.6,.9]:
        for b in [.1,.3,.6,1.0,1.4]:
            A=np.array([[a,b],[0,a]]); B=A.T; rho=float(max(abs(np.linalg.eigvals(B@A)))); assert (rho>1+1e-10)==(b>1-a*a+1e-10)
            z=np.array([.0001,.0001]); trajectory=[float(np.linalg.norm(z))]
            for i in range(100):
                z=np.tanh(A@z); z=np.tanh(B@z); trajectory.append(float(np.linalg.norm(z)))
            switch.append(dict(a=a,b=b,rho_period=rho,initial=trajectory[0],final=trajectory[-1],trajectory=trajectory))
    result=dict(split=[len(tr),len(va),len(te)],teachers=teachers,rows=rows,aggregate=agg,sensitivity=sensitivity,switch=switch,versions={'torch':torch.__version__},counts={str(h):dict(parameters=sum(p.numel() for p in Net(h).parameters()),macs=6*(5*h+h*h+2*h)) for h in [16,32]})
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,ax=plt.subplots(1,3,figsize=(13,4)); xx=np.arange(4)
    for i,label in enumerate(agg):
        ax[0].bar(xx+(i-.5)*.36,[np.sqrt(agg[label][m]['mixed_mse']) for m in MODES],.34,label=label.replace('_',' '))
        ax[1].bar(xx+(i-.5)*.36,[np.sqrt(agg[label][m]['odd_mse']) for m in MODES],.34,label=label.replace('_',' '))
    for i,title in enumerate(['Mixed curvature RMSE','Odd response RMSE']): ax[i].set_xticks(xx,MODES); ax[i].set_title(title); ax[i].legend(fontsize=8)
    for r in switch:
        if r['a']==.6: ax[2].semilogy(r['trajectory'],label=f"b={r['b']}")
    ax[2].set(title='Switched bounded system (a=.6)',xlabel='Two-step periods',ylabel='State norm'); ax[2].legend(fontsize=8); fig.tight_layout(); fig.savefig(root/'results.svg'); fig.savefig(root/'results.png',dpi=150)
if __name__=='__main__': main()
