"""Independently verify archived forecasts, metrics and coordinate separation."""
import json, math, hashlib, sys
from pathlib import Path
p=Path(sys.argv[1]); raw=p.read_bytes(); d=json.loads(raw)
rows=d['forecasts']; U=1572864000
assert len(rows)==60 and len({(r['run'],r['origin']) for r in rows})==len(rows)
assert all(r['origin']>=17*U and r['end']==r['origin']+3*U and r['start']>=13*U and r['start']<=r['origin'] for r in rows)
assert all(n==25 for n in d['train_counts'].values())
models={'loss_tokens':2,'target_history':5,'static_precursor':6,'velocity':7,'acceleration':8}
maxerr=0.
for r in rows:
    assert r['pred']['persistence']==max(1e-5,min(1-1e-5,r['p']))
    for name,k in models.items():
        fit=d['fits'][r['run']][name]; z=fit['w'][0]+math.fsum(w*(x-m)/s for w,x,m,s in zip(fit['w'][1:],r['x'][:k],fit['mean'],fit['sd']))
        q=max(1e-5,min(1-1e-5,1/(1+math.exp(-z))))
        maxerr=max(maxerr,abs(q-r['pred'][name]))
assert maxerr<1e-12
metrics={}
for name in ['persistence',*models]:
    pq=[(r['pred'][name],r['y']) for r in rows]; n=len(pq)
    ll=math.fsum(-y*math.log(q)-(1-y)*math.log1p(-q) for q,y in pq)/n
    bias=math.fsum(q-y for q,y in pq)/n
    mse=math.fsum((q-y)**2 for q,y in pq)/n
    ece=math.fsum(abs(math.fsum(q-y for q,y in pq if min(9,int(q*10))==i)) for i in range(10))/n
    metrics[name]={'log_loss':ll,'bias':bias,'mse':mse,'ece':ece}
    assert all(abs(v-d['test'][name][k])<1e-12 for k,v in metrics[name].items())
print(json.dumps({'input_sha256':hashlib.sha256(raw).hexdigest(),'rows':len(rows),'max_prediction_error':maxerr,'earliest_test_feature_token':min(r['start'] for r in rows),'metrics':metrics},indent=2,sort_keys=True))
