import json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import log_loss

torch.set_num_threads(1)
root=Path(__file__).resolve().parent
X,y=load_digits(return_X_y=True); X=torch.tensor(X.reshape(-1,8,8)/16,dtype=torch.float32); y=torch.tensor(y)
tr,rest=train_test_split(np.arange(len(y)),test_size=.30,random_state=20261205,stratify=y)
va,te=train_test_split(rest,test_size=.5,random_state=20261205,stratify=y[rest])
class Net(nn.Module):
    def __init__(self,h):
        super().__init__(); self.h=h; self.r=nn.RNN(8,h,batch_first=True); self.o=nn.Linear(h,10)
    def forward(self,x): return self.o(self.r(x)[0])
def center(x): return x-x.mean(-1,keepdim=True)
def pulse(x,row,seed):
    g=torch.Generator().manual_seed(seed); p=torch.zeros_like(x); p[:,row]=.25*(2*torch.randint(0,2,(len(x),8),generator=g)-1); return p
def response(model,x,p): return center(model(x+p)-model(x-p))/2

def train(seed,mode,teacher=None):
    torch.manual_seed(seed); m=Net(48 if teacher is None else 24); opt=torch.optim.Adam(m.parameters(),lr=.003); gen=torch.Generator().manual_seed(seed+1000)
    for ep in range(35):
        for ix in torch.randperm(len(tr),generator=gen).split(64):
            i=tr[ix.numpy()]; x=X[i]; target=y[i]; z=m(x)
            loss=F.cross_entropy(z[:,-1],target)+.3*F.cross_entropy(z[:,2:].reshape(-1,10),target[:,None].expand(-1,6).reshape(-1))
            if teacher is not None:
                p=pulse(x,2,seed*100000+ep*100+int(ix[0])); zp,zm=m(x+p),m(x-p)
                with torch.no_grad(): t,tp,tm=teacher(x),teacher(x+p),teacher(x-p)
                loss=loss+.25*sum(F.mse_loss(center(a[:,-1]),center(b[:,-1])) for a,b in [(z,t),(zp,tp),(zm,tm)])/3
                sr=center(zp-zm)/2; rr=center(tp-tm)/2
                if mode=='immediate': loss=loss+F.mse_loss(sr[:,2],rr[:,2])
                if mode=='multi': loss=loss+F.mse_loss(sr[:,2:],rr[:,2:])
                if mode=='absolute': loss=loss+.25*(F.mse_loss(center(zp[:,2:]),center(tp[:,2:]))+F.mse_loss(center(zm[:,2:]),center(tm[:,2:])))/2
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

def rounded(x): return round(float(x),8)
def evaluate(t,students):
    out={}; rng=np.random.default_rng(410); boots=rng.integers(0,len(te),(1000,len(te)))
    with torch.no_grad():
        for row in [2,4]:
            x=X[te]; p=pulse(x,row,940+row); truth=response(t,x,p)[:,row:]; out[str(row)]={}
            per={}
            for mode,ms in students.items():
                logits=torch.stack([m(x)[:,-1] for m in ms]); pred=torch.stack([response(m,x,p)[:,row:] for m in ms]); sq=(pred-truth).square(); ens=(pred.mean(0)-truth).square(); acc=(logits.mean(0).argmax(-1)==y[te]).float(); per[mode]=(ens.mean((1,2)).numpy(),acc.numpy())
                out[str(row)][mode]={'seed_accuracy':[rounded(v) for v in (logits.argmax(-1)==y[te]).float().mean(1)],'seed_rmse':[rounded(v) for v in sq.mean((1,2,3)).sqrt()], 'ensemble_accuracy':rounded(acc.mean()),'ensemble_rmse':rounded(ens.mean().sqrt()),'ensemble_final_rmse':rounded(ens[:,-1].mean().sqrt())}
            for mode in ['immediate','multi','absolute']:
                diff=per['final'][0]-per[mode][0]; ad=per[mode][1]-per['final'][1]; out[str(row)][mode]['mse_advantage_bootstrap']=[rounded(v) for v in np.quantile(diff[boots].mean(1),[.025,.975])]; out[str(row)][mode]['accuracy_advantage_bootstrap']=[rounded(v) for v in np.quantile(ad[boots].mean(1),[.025,.975])]
    return out

def forecast(t):
    # At pulse row observe all centered class responses; predict final response.
    # Common input includes planned subsequent rows and target identity; no destination values.
    def data(ids,row,seed):
        x=X[ids]; p=pulse(x,row,seed)
        with torch.no_grad(): r=response(t,x,p).numpy()
        a=r[:,row]; b=r[:,-1]; own=a.reshape(-1,1); ident=np.tile(np.eye(10),(len(ids),1)); drive=np.repeat(x[:,row:].numpy().reshape(len(ids),-1),10,axis=0)
        # Fixed width for different pulse times: zero-pad rows before pulse.
        drive=np.repeat((x*(torch.arange(8)[None,:,None]>=row)).numpy().reshape(len(ids),64),10,axis=0)
        common=np.column_stack([ident,own,own**2,own**3,drive,drive**2]); allr=np.repeat(a,10,axis=0); inter=np.column_stack([common,allr,allr*own]); return own[:,0],b.ravel(),common,inter
    a,b,c,d=data(tr,2,111); av,bv,cv,dv=data(va,2,112); result={}
    for row in [2,4]:
        at,bt,ct,dt=data(te,row,113+row); preds={'persistence':(av,at),'history':(np.full_like(bv,b.mean()),np.full_like(bt,b.mean()))}; penalties={}
        for name,xx,vv,tt in [('common',c,cv,ct),('cross',d,dv,dt)]:
            scaler=StandardScaler().fit(xx); xx,vv,tt=[scaler.transform(z) for z in [xx,vv,tt]]; candidates=[]
            for alpha in [.1,1,10,100,1000]:
                m=Ridge(alpha=alpha).fit(xx,b); pv=m.predict(vv); candidates.append((np.mean((pv-bv)**2),alpha,pv,m.predict(tt)))
            _,alpha,pv,pt=min(candidates,key=lambda z:z[0]); preds[name]=(pv,pt); penalties[name]=alpha
        rr={}; ev=np.abs(bt-at)>=.25
        for name,(pv,pt) in preds.items():
            residual=(bv-pv); # empirical validation residual distribution, no test calibration
            # batch evaluation avoids an enormous tiled matrix
            prob=np.concatenate([((np.abs(v[:,None]+residual[None,:])>=.25).sum(1)+1)/(len(residual)+2) for v in np.array_split(pt-at,40)])
            rr[name]={'mse':rounded(np.mean((pt-bt)**2)),'brier':rounded(np.mean((prob-ev)**2)),'logloss':rounded(log_loss(ev,prob,labels=[False,True]))}
        rng=np.random.default_rng(800+row); ids=rng.integers(0,len(te),(1000,len(te))); cross=preds['cross'][1]; ci={}
        for name in ['persistence','history','common']:
            diff=((preds[name][1]-bt)**2-(cross-bt)**2).reshape(-1,10).mean(1); ci[name]=[rounded(v) for v in np.quantile(diff[ids].mean(1),[.025,.975])]
        result[str(row)]={'metrics':rr,'ridge':penalties,'events':int(ev.sum()),'targets':len(ev),'cross_mse_advantage_bootstrap':ci}
    return result

def main():
    teacher=train(71,'teacher'); students={mode:[train(seed,mode,teacher) for seed in [17,29,43]] for mode in ['final','immediate','multi','absolute']}
    with torch.no_grad(): accuracy=rounded((teacher(X[te])[:,-1].argmax(-1)==y[te]).float().mean())
    counts={str(h):{'parameters':sum(p.numel() for p in Net(h).parameters()),'matrix_macs':8*(8*h+h*h+10*h)} for h in [24,48]}
    result={'split':[len(tr),len(va),len(te)],'teacher_accuracy':accuracy,'counts':counts,'distillation':evaluate(teacher,students),'forecast':forecast(teacher)}
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
    # Plot actual output using matplotlib; vector SVG.
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4)); modes=list(students); xx=np.arange(len(modes))
    for j,row in enumerate(['2','4']):
        a=ax[j]; vals=[result['distillation'][row][m]['ensemble_rmse'] for m in modes]; a.bar(xx,vals); a.set_xticks(xx,modes,rotation=25); a.set_ylabel('Signed response RMSE (logits)'); a.set_title('Pulse row '+row); a.set_ylim(0,max(vals)*1.15)
    fig.tight_layout(); fig.savefig(root/'results.svg'); fig.savefig(root/'results.png',dpi=160)
if __name__=='__main__': main()
