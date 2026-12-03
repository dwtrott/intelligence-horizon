import json, math, hashlib, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
SPECS=[('cross_domain_noise','3c23c2dbe484407081a9ee4cdfd08ebdbdda889c076ab63d6d84ebc6ca549652','new',['mean5','persistence','static','raw_v','raw_a','adj_a']),('dynamic_loss_control','19e8be1336d9c51c25ddea390b14496da4a7c414ba5c6729c919b98130086377','preds',['mean5','persistence','lossdyn_static','lossdyn_velocity','lossdyn_acceleration'])]
def weight(rs):
 c=Counter(r['run'] for r in rs);return np.array([1/(len(c)*c[r['run']]) for r in rs])
def clip(p):return min(1-1e-6,max(1e-6,p))
def ll(p,y):return -y*np.log(p)-(1-y)*np.log1p(-p)
def mixture(h,k,m):
 def grad(l):
  g=l
  for r in h:
   a=r[k]['mean5'];d=r[k][m]-a;p=a+l*d
   g+=d*(p-r['y'])/(p*(1-p))
  return g
 if grad(0)>=0:return 0.
 if grad(1)<=0:return 1.
 a,b=0.,1.
 for _ in range(60):
  mid=(a+b)/2
  if grad(mid)<0:a=mid
  else:b=mid
 l=(a+b)/2;assert abs(grad(l))<1e-10;return l
def audit(d,spec):
 name,h,k,models=spec;raw=(d/(name+'.json')).read_bytes();assert hashlib.sha256(raw).hexdigest()==h
 rows=json.loads(raw)['forecasts'];runs=defaultdict(list)
 assert len({(r['run'],r['origin'],r['destination']) for r in rows})==len(rows)
 for r in rows:
  assert max(r['history'])<=r['origin']<r['destination'];assert all(0<r[k][m]<1 for m in models);runs[r['run']].append(r)
 for r in rows:
  past=[s for s in runs[r['run']] if s['destination']<r['origin']];assert all(s['origin']<s['destination']<r['origin'] for s in past)
  r['feedback']=[s['destination'] for s in past];r['lambda']={};pred={m:r[k][m] for m in models}
  for m in models:
   pred['adapt_'+m]=clip(r[k][m]-sum(s[k][m]-s['y'] for s in past)/(len(past)+2))
   if m not in ['mean5','persistence']:
    l=mixture(past,k,m);r['lambda'][m]=l;a=r[k]['mean5'];p=r[k][m];pred['mix_'+m]=a+l*(p-a);pred['half_'+m]=(a+p)/2
  r['out']=pred
 groups={'all':rows,'feedback':[r for r in rows if r['feedback']],**{s:[r for r in rows if r['size']==s] for s in sorted({r['size'] for r in rows})}}
 contrasts=[('mean5',m) for m in models if m!='mean5']+[( 'adapt_mean5','adapt_'+m) for m in models if m!='mean5']+[( 'mean5',p+m) for m in models if m not in ['mean5','persistence'] for p in ['mix_','half_']]+[('mean5','adapt_mean5')]
 results={}
 for label,rs in groups.items():
  if not rs:continue
  w=weight(rs);y=np.array([r['y'] for r in rs]);metrics={};losses={}
  for m in rs[0]['out']:
   p=np.array([r['out'][m] for r in rs]);losses[m]=ll(p,y);idx=np.minimum(9,(10*p).astype(int));metrics[m]=dict(log_loss=float(w@losses[m]),brier=float(w@(y*(1-p)**2+(1-y)*p**2)),bias=float(w@(p-y)),ece10=sum(abs(float(w[idx==i]@(p[idx==i]-y[idx==i]))) for i in range(10)))
  comp={}
  for a,b in contrasts:
   delta=losses[a]-losses[b];c={'improvement':float(w@delta)}
   for cluster in ['size','corpus']:
    vals=[]
    for v in sorted({r[cluster] for r in rs}):
     ii=[i for i,r in enumerate(rs) if r[cluster]==v];vals.append(float(weight([rs[i] for i in ii])@delta[ii]))
    if len(vals)>1:
     rng=np.random.default_rng(20261202);c[cluster+'_descriptive_95']=np.quantile(np.array(vals)[rng.integers(len(vals),size=(5000,len(vals)))].mean(axis=1),[.025,.975]).tolist()
   comp[a+' minus '+b]=c
  results[label]={'n':len(rs),'runs':len({r['run'] for r in rs}),'cold':sum(not r['feedback'] for r in rs),'mean_feedback':float(w@np.array([len(r['feedback']) for r in rs])),'mean_lambda':{m:float(w@np.array([r['lambda'][m] for r in rs])) for m in rs[0]['lambda']},'metrics':metrics,'contrasts':comp}
 return {'input_sha256':h,'groups':results,'forecasts':[{k:r[k] for k in ['run','size','corpus','origin','destination','y','feedback','lambda','out']} for r in rows]}
if __name__=='__main__':
 d=Path(sys.argv[1]);print(json.dumps({s[0]:audit(d,s) for s in SPECS},sort_keys=True,indent=2,allow_nan=False))
