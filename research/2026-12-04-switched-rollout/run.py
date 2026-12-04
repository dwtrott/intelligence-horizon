import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
z=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(z.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
P=json.loads(zipfile.ZipFile(z).read('panel.json'));steps=sorted({r['step'] for r in P});seeds=list(range(1,10));sizes=[14,31,70]
D={(r['size'],r['seed'],r['step']):np.array(r['counts'])/1000 for r in P};assert len(D)==405
names=['null','additive','interactions']; penalties=[.001,.01,.1,1,10]
def feat(n,t,x,j,mode):
    a=np.array([np.log(n),np.log(t),x[j]]); b=[*a,*[a[i]*a[k] for i in range(3) for k in range(i,3)]]
    if mode!='null':b.extend([x[k] for k in range(4) if k!=j]+[x[k]**2 for k in range(4) if k!=j])
    if mode=='interactions':b.extend([x[k]*x[l] for k in range(4) for l in range(k+1,4)])
    return np.array(b)
def train(ss,cut,mode,pen):
    rr=[(n,t,v,D[n,s,t],D[n,s,v]) for n in sizes for s in ss for t,v in zip(steps,steps[1:]) if v<=cut];fits=[]
    for j in range(4):
        X=np.array([feat(n,t,x,j,mode) for n,t,v,x,y in rr]);mu=X.mean(0);sd=np.maximum(X.std(0),1e-10);X=np.column_stack([np.ones(len(X)),(X-mu)/sd]);p=np.array([x[j] for n,t,v,x,y in rr]);y=np.array([y[j] for n,t,v,x,y in rr]);w=-np.expm1(-np.array([v-t for n,t,v,x,y in rr])/10000)
        def fg(b):
            e=expit(X@b);q=np.clip(p+w*(e-p),1e-9,1-1e-9);g=w*e*(1-e)*(q-y)/(q*(1-q));return np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))+.5*pen*(b[1:]@b[1:]), X.T@g/len(y)+pen*np.r_[0,b[1:]]
        f=minimize(fg,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000});assert np.max(abs(fg(f.x)[1]))<1e-7;fits.append((mu,sd,f.x))
    return fits
def rollout(fits,ss,origin,end,mode):
    rows=[]
    for n in sizes:
        for s in ss:
            x=D[n,s,origin].copy();t=origin
            for v in steps:
                if not origin<v<=end:continue
                e=np.array([expit(np.r_[1,(feat(n,t,x,j,mode)-mu)/sd]@b) for j,(mu,sd,b) in enumerate(fits)]);x=x+(-np.expm1(-(v-t)/10000))*(e-x);assert np.all((x>=0)&(x<=1));rows.append((n,s,v,x.copy(),D[n,s,v]));t=v
    return rows
def ll(y,p):
    p=np.clip(p,1e-9,1-1e-9);return -y*np.log(p)-(1-y)*np.log1p(-p)
records={}; selections=[]
for test in [[1,4,7],[2,5,8],[3,6,9]]:
    tr=[s for s in seeds if s not in test];inner=[tr[::2],tr[1::2]];sel={}
    for mode in names:
        scores=[]
        for pen in penalties:
            a=[]
            for val in inner:
                fit=train([s for s in tr if s not in val],70000,mode,pen);a.extend(float(ll(y[0],x[0])) for n,s,v,x,y in rollout(fit,val,70000,100000,mode))
            scores.append(float(np.mean(a)))
        pen=penalties[int(np.argmin(scores))];sel[mode]={'penalty':pen,'inner_logloss':scores};fit=train(tr,100000,mode,pen)
        for n,s,v,x,y in rollout(fit,test,100000,143000,mode):
            key=(n,s,v);r=records.setdefault(key,{'size':n,'seed':s,'dest':v,'y':y.tolist(),'pred':{'persistence':D[n,s,100000].tolist(),'historical':np.mean([D[n,s,t] for t in steps if t<=100000][-5:],axis=0).tolist()}});r['pred'][mode]=x.tolist()
    selections.append({'test':test,'selection':sel})
rows=[records[k] for k in sorted(records)];assert len(rows)==108
Y=np.array([r['y'] for r in rows]);S=np.array([r['seed'] for r in rows]);V=np.array([r['dest'] for r in rows]);metrics={};losses={}
for name in rows[0]['pred']:
    X=np.array([r['pred'][name] for r in rows]);L=ll(Y,X);losses[name]=L[:,0];metrics[name]={'logloss':L.mean(0).tolist(),'brier':np.mean(Y*(1-X)**2+(1-Y)*X**2,axis=0).tolist(),'bias':(X-Y).mean(0).tolist(),'target_by_horizon':{str(v):float(L[V==v,0].mean()) for v in sorted(set(V))}}
ix=np.random.default_rng(20261204).integers(0,9,(20000,9));contrasts={}
for a,b in [('historical','null'),('persistence','null'),('null','additive'),('additive','interactions'),('null','interactions')]:
    d=losses[a]-losses[b];m=np.array([d[S==s].mean() for s in seeds]);contrasts[a+'-'+b]=[float(d.mean()),*np.quantile(m[ix].mean(1),[.025,.975]).tolist(),int(sum(m>0))]
A=[np.array([[.5,0],[.3,.2]]),np.array([[.5,.3],[0,.2]])];b=np.array([1.,0]);c=b.copy()
def g(word):
    x=b.copy()
    for i in word:x=A[i]@x
    return float(c@x)
words=[(),(0,),(1,)];H=np.array([[g(u+v) for u in words] for v in words]);sv=np.linalg.svd(H,compute_uv=False);assert np.linalg.matrix_rank(H)==2
frozen=[int(np.linalg.matrix_rank([[g((i,)*(j+k)) for k in range(3)] for j in range(3)])) for i in range(2)];assert frozen==[1,1]
assert max(np.linalg.norm(a,2) for a in A)<1
result={'n':len(rows),'metrics':metrics,'contrasts':contrasts,'selection':selections,'target_events':int(np.sum(Y[:,0]>=.75)),'synthetic':{'matrices':[a.tolist() for a in A],'norms':[float(np.linalg.norm(a,2)) for a in A],'hankel':H.tolist(),'singular_values':sv.tolist(),'frozen_ranks':frozen,'rank':2,'one_state_error_lower_bound':float(sv[1]/3),'mixed_01':g((0,1)),'mixed_10':g((1,0))}}
for name,obj in [('summary',result),('predictions',rows)]: (out/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
plt.rcParams['svg.hashsalt']='ih-switched';fig,ax=plt.subplots(1,2,figsize=(10,4));k=np.arange(7);ax[0].plot(k,[g((0,)*j) for j in k],'o-',label='Frozen (either regime)');ax[0].plot(k,[g(tuple(i%2 for i in range(j))) for j in k],'s-',label='Alternating');ax[0].set(xlabel='Steps after pulse',ylabel='Response',title='Synthetic switched response');ax[0].legend();
for name in metrics:ax[1].plot(sorted(set(V)),[metrics[name]['target_by_horizon'][str(v)] for v in sorted(set(V))],'.-',label=name)
ax[1].set(xlabel='Destination step',ylabel='Target log loss',title='Real held-out recursive forecasts');ax[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'rollout.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(result,sort_keys=True))
