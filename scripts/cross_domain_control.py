import sys,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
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
 assert ds[0]['features']==ds[1]['features'] and len(ds[0]['features'])==11
 result={};gap=0.;gradmax=0.;nf=0
 for j,name in enumerate(['arc','math']):
  parts=[]
  for part,n in [('training',227),('forecasts',255)]:
   aa,bb=ds[j][part],ds[1-j][part];other={key(r):r for r in bb};assert len(aa)==len(other)==len(bb)==n and len({key(r) for r in aa})==n
   rr=[]
   for r in aa:
    z=other[key(r)];assert all(r[k]==z[k] for k in ['size','corpus','phase']) and r['x'][:5]==z['x'][:5];assert max(r['history'])==r['origin']<r['destination']
    rr.append(dict(r,cross=z['x'][8:11],new={'persistence':r['p']}))
   parts.append(rr)
  tr,te=parts;assert max(r['destination'] for r in tr)<min(min(r['history']) for r in te)
  def design(rs,source,n):return np.array([r['x'][:8]+(r['x'][8:8+n] if source=='own' else r['cross'][:n]) for r in rs])
  specs={'history':('own',0),**{f'{s}{n}':(s,n) for s in ['own','cross'] for n in [1,2,3]}};fits={}
  for size,corpus in sorted({(r['size'],r['corpus']) for r in te}):
   t=[r for r in tr if r['size']!=size and r['corpus']!=corpus];e=[r for r in te if r['size']==size and r['corpus']==corpus];w=weights(t)*len(t);y=np.array([r['y'] for r in t]);fits[size+'/'+corpus]={}
   for model,(s,n) in specs.items():
    X,Z=design(t,s,n),design(e,s,n);mu=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));active=sd>1e-10
    def prep(v):return np.c_[np.ones(len(v)),np.where(active,(v-mu)/np.where(active,sd,1),0.)]
    X,Z=prep(X),prep(Z);pen=np.r_[0.,np.ones(X.shape[1]-1)]
    def f(b):
     z=X@b;return np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.sum(pen*b*b)
    def g(b):return X.T@(w*(expit(X@b)-y))+pen*b
    def h(b):
     p=expit(X@b);return X.T@((w*p*(1-p))[:,None]*X)+np.diag(pen)
    u=minimize(f,np.zeros(X.shape[1]),jac=g,method='BFGS',options={'gtol':1e-9});v=minimize(f,np.zeros(X.shape[1]),jac=g,hess=h,method='trust-exact',options={'gtol':1e-9});p=expit(Z@u.x);d=float(np.max(abs(p-expit(Z@v.x))));gm=max(float(np.max(abs(g(u.x)))),float(np.max(abs(g(v.x)))));assert d<2e-6 and gm<2e-6;gap=max(gap,d);gradmax=max(gradmax,gm);nf+=1
    fits[size+'/'+corpus][model]={'beta':u.x.tolist(),'mean':mu.tolist(),'sd':sd.tolist(),'active':active.tolist(),'n_train':len(t),'n_test':len(e)}
    for r,q in zip(e,p):r['new'][model]=float(q)
  groups={'all':te,**{s:[r for r in te if r['size']==s] for s in sorted({r['size'] for r in te})},**{s:[r for r in te if r['phase']=='test_'+s] for s in ['constant','cooldown']}}
  metrics={};pairs=[('persistence','own3'),('persistence','cross3')]+[(f'{s}{n-1}' if n>1 else 'history',f'{s}{n}') for s in ['own','cross'] for n in [1,2,3]]+[(f'cross{n}',f'own{n}') for n in [1,2,3]]
  for group,rs in groups.items():
   w=weights(rs);y=np.array([r['y'] for r in rs]);m={};ls={}
   for k in rs[0]['new']:
    p=np.array([r['new'][k] for r in rs]);ls[k]=loss(y,p);m[k]={'log_loss':float(w@ls[k]),'squared_score_error':float(w@((y-p)**2)),'bias':float(w@(p-y)),'ece10':sum(abs(float(w[z]@(p[z]-y[z]))) for i in range(10) for z in [(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)])}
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
  result[name]={'groups':metrics,'fits':fits,'forecasts':[{k:r[k] for k in ['run','size','corpus','phase','history','origin','destination','y','new']} for r in te]}
 Path(out).write_text(json.dumps({'input_sha256':H,'n_fits':nf,'max_optimizer_prediction_gap':gap,'max_gradient':gradmax,'targets':result},sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
