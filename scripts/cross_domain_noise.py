import sys,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
H=['859eb93c6592bfd7547cbc06382c802ab403738184558f7e9860d1e7ecb52103','74fbe1ac53fe19e37a30e49b6121c01ea230d0359350130881f0cec3e03761f4']
def key(r):return (r['run'],tuple(r['history']),r['origin'],r['destination'])
def weights(rs):
 c=Counter(r['run'] for r in rs);return np.array([1/(len(c)*c[r['run']]) for r in rs])
def loss(y,p):
 p=np.clip(p,1e-6,1-1e-6);return -y*np.log(p)-(1-y)*np.log1p(-p)
def main(a,b,out):
 ds=[]
 for path,h in zip([a,b],H):
  raw=Path(path).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;ds.append(json.loads(raw))
 parts=[]
 for part,n in [('training',227),('forecasts',255)]:
  aa,bb=ds[0][part],ds[1][part];other={key(r):r for r in aa};assert len(other)==len(bb)==len({key(r) for r in bb})==n
  rr=[]
  for r in bb:
   z=other[key(r)];assert r['x'][:5]==z['x'][:5] and r['geometry']==z['geometry'] and all(r[k]==z[k] for k in ['size','corpus','phase']);assert max(r['history'])==r['origin']<r['destination'] and r['p']==r['target_history'][-1]
   G=np.array(z['geometry']);assert np.min(np.linalg.eigvalsh(G))>0
   l,v,A=z['x'][8:11];v0=v/np.sqrt(G[0,0]);a0=(A-G[1,0]/G[0,0]*v)/np.sqrt(G[1,1]-G[1,0]**2/G[0,0]);m=float(np.mean(r['target_history']))
   rr.append(dict(r,mean5=m,raw=[l,v,A],adjusted=[l,v0,a0],new={'mean5':m,'persistence':r['p']}))
  parts.append(rr)
 tr,te=parts;assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te)
 specs={'loss_compute':('raw',0,5),'history':('raw',0,8),'static':('raw',1,8),'raw_v':('raw',2,8),'raw_a':('raw',3,8),'adj_v':('adjusted',2,8),'adj_a':('adjusted',3,8)}
 def design(rs,s,n,k):return np.array([[r['mean5']]+r['x'][:k]+r[s][:n] for r in rs])
 fits={};gap=0.;gm=0.
 for size,corpus in sorted({(r['size'],r['corpus']) for r in te}):
  t=[r for r in tr if r['size']!=size and r['corpus']!=corpus];e=[r for r in te if r['size']==size and r['corpus']==corpus];w=weights(t)*len(t);y=np.array([r['y'] for r in t]);fits[size+'/'+corpus]={}
  a=logit(np.clip([r['mean5'] for r in t],1e-6,1-1e-6));b=logit(np.clip([r['mean5'] for r in e],1e-6,1-1e-6))
  for model,(s,n,k) in specs.items():
   X,Z=design(t,s,n,k),design(e,s,n,k);mu=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));active=sd>1e-10
   def prep(v):return np.c_[np.ones(len(v)),np.where(active,(v-mu)/np.where(active,sd,1),0.)]
   X,Z=prep(X),prep(Z);pen=np.r_[0.,np.ones(X.shape[1]-1)]
   def f(beta):
    z=X@beta+a;return np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.sum(pen*beta**2)
   def g(beta):return X.T@(w*(expit(X@beta+a)-y))+pen*beta
   def h(beta):
    p=expit(X@beta+a);return X.T@((w*p*(1-p))[:,None]*X)+np.diag(pen)
   u=minimize(f,np.zeros(X.shape[1]),jac=g,method='BFGS',options={'gtol':1e-9});v=minimize(f,np.zeros(X.shape[1]),jac=g,hess=h,method='trust-exact',options={'gtol':1e-9});p=expit(Z@u.x+b);d=float(np.max(abs(p-expit(Z@v.x+b))));q=max(float(np.max(abs(g(u.x)))),float(np.max(abs(g(v.x)))));assert d<2e-6 and q<2e-6;gap=max(gap,d);gm=max(gm,q)
   fits[size+'/'+corpus][model]={'beta':u.x.tolist(),'mean':mu.tolist(),'sd':sd.tolist(),'active':active.tolist(),'n_train':len(t),'n_test':len(e)}
   for r,z in zip(e,p):r['new'][model]=float(z)
 groups={'all':te,**{s:[r for r in te if r['size']==s] for s in sorted({r['size'] for r in te})},**{s:[r for r in te if r['phase']=='test_'+s] for s in ['constant','cooldown']}}
 metrics={};pairs=[('loss_compute','history'),('history','static'),('static','raw_v'),('raw_v','raw_a'),('static','adj_v'),('adj_v','adj_a'),('raw_a','adj_a'),('mean5','raw_a'),('mean5','adj_a')]
 for group,rs in groups.items():
  w=weights(rs);y=np.array([r['y'] for r in rs]);m={};ls={}
  for k in rs[0]['new']:
   p=np.array([r['new'][k] for r in rs]);ls[k]=loss(y,p);m[k]={'log_loss':float(w@ls[k]),'squared_score_error':float(w@((y-p)**2)),'brier':float(w@(y*(1-p)**2+(1-y)*p**2)),'bias':float(w@(p-y)),'ece10':sum(abs(float(w[z]@(p[z]-y[z]))) for i in range(10) for z in [(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)])}
  contrasts={}
  for u,v in pairs:
   d=ls[u]-ls[v];c={'improvement':float(w@d)}
   for cluster in ['size','corpus']:
    vals=[]
    for k in sorted({r[cluster] for r in rs}):
     ii=[i for i,r in enumerate(rs) if r[cluster]==k];vals.append(float(weights([rs[i] for i in ii])@d[ii]))
    if len(vals)>1:
     rng=np.random.default_rng(20261202);x=np.array(vals)[rng.integers(len(vals),size=(5000,len(vals)))].mean(axis=1);c[cluster+'_descriptive_95']=np.quantile(x,[.025,.975]).tolist()
   contrasts[u+' minus '+v]=c
  metrics[group]={'n':len(rs),'metrics':m,'contrasts':contrasts}
 Path(out).write_text(json.dumps({'input_sha256':H,'n_fits':sum(map(len,fits.values())),'max_optimizer_prediction_gap':gap,'max_gradient':gm,'groups':metrics,'fits':fits,'forecasts':[{k:r[k] for k in ['run','size','corpus','phase','history','origin','destination','y','new']} for r in te]},sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
