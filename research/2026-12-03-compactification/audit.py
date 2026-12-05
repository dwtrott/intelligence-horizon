import json, hashlib, zipfile, sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
def load(id,name,sha):
 p=root/f'github-actions-artifact-{id}.zip'; assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 with zipfile.ZipFile(p) as z:return json.loads(z.read(name))
def audit(d,olmo,unseen=False):
 tr=[r for r in d['train'] if not unseen or r['run'][1]!='530M']; te=d['test']; assert len(te)==(28 if olmo else 117)
 def features(rows):
  return np.array([(r['features'] if olmo else r)['controls'] for r in rows])
 a,b=features(tr),features(te); mu=a.mean(0); s=a.std(0); keep=s>1e-10; a,b=(a[:,keep]-mu[keep])/s[keep],(b[:,keep]-mu[keep])/s[keep]
 # Remove algebraic redundancy via SVD of training-only controls.
 _,sv,v=np.linalg.svd(a,full_matrices=False); rank=int(sum(sv>sv[0]*1e-10)); v=v[:rank].T
 a,b=a@v,b@v
 # RMS distance in retained orthonormal control coordinates; no whitening.
 dt=cdist(a,a)/np.sqrt(rank); de=cdist(b,a)/np.sqrt(rank)
 if olmo:
  # Same trajectory: exclude overlapping histories or forecast horizons (32k steps).
  t=np.array([r['origin'] for r in tr]); dt[np.abs(t[:,None]-t[None,:])<=32000]=np.inf
 else:
  groups=[tuple(r['run']) for r in tr]; dt[np.array([[g==h for h in groups] for g in groups])]=np.inf
 nearest=dt.min(1); assert np.isfinite(nearest).all(); test=de.min(1); cutoff=float(np.quantile(nearest,.95));
 lo,hi=features(tr).min(0),features(tr).max(0); raw=features(te); outside=(raw<lo-1e-10)|(raw>hi+1e-10)
 return dict(train=len(tr),test=len(te),rank=rank,features=len(lo),train_reference_q95=cutoff,train_median=float(np.median(nearest)),test_median=float(np.median(test)),test_above_q95=int(sum(test>cutoff)),test_any_outside_range=int(sum(outside.any(1))),outside_by_control=outside.sum(0).tolist(),test_distance=test.tolist(),reference_distance=nearest.tolist())
d=load('15765220501','controlled.json','21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'); o=load('15776037698','results.json','1313ddb31870c0621917bbc298c83bc511b04a0db9564ccb43f1047feda2e1f0')
r={'DataDecide':audit(d,False),'Unseen530':audit(d,False,True),'OLMo2':audit(o,True)}
(out/'support.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
print(json.dumps({k:{a:b for a,b in x.items() if not a.endswith('_distance')} for k,x in r.items()},indent=2))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="340" viewBox="0 0 720 340">','<rect width="720" height="340" fill="white"/>','<g font-family="sans-serif" fill="#182b40">','<text x="24" y="30" font-size="19">Driver-support audit: held-out origins outside training support</text>','<text x="24" y="53" font-size="13">Blue: nearest-neighbor distance above fitting 95th percentile; orange: any control outside range</text>']
for i,(k,v) in enumerate(r.items()):
 y=88+i*78; svg.append(f'<text x="24" y="{y}" font-size="14">{k}</text>')
 for j,(key,color) in enumerate([('test_above_q95','#3274a1'),('test_any_outside_range','#c46c24')]):
  n=v[key]; w=480*n/v['test']; yy=y+7+24*j
  svg.append(f'<rect x="170" y="{yy}" width="480" height="18" fill="#e9edf1"/><rect x="170" y="{yy}" width="{w:.3f}" height="18" fill="{color}"/><text x="660" y="{yy+14}" font-size="13">{n}/{v["test"]}</text>')
svg.append('</g></svg>'); (out/'support.svg').write_text('\n'.join(svg)+'\n')
