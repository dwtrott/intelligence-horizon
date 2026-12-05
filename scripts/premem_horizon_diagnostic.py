import hashlib, itertools, json, math, sys
from pathlib import Path
from statistics import mean
raw=Path(sys.argv[1]).read_bytes()
sha=hashlib.sha256(raw).hexdigest()
assert sha=='ba93646b06a667c771c44861c5499ef8b4b34916f1eb974f205ee6f29f6c42eb'
p=json.loads(raw)
idx={(r['run'],r['step']):r['test']['correct'] for r in p['panel']}
assert len(idx)==len(p['panel'])
runs=p['test_runs']; models=sorted(p['scores']); rows=[]
for r in p['test']:
    run,t=r['run'],r['origin']; assert r['history_steps'][-1]==t and max(r['history_steps'])==t
    assert idx[run,t]==r['target']==r['predictions']['persistence']
    assert idx[run,r['destination']]==r['y'] and r['destination']==t+156
    if (run,t+312) not in idx: continue
    rows.append(dict(run=run,origin=t,y156=r['y'],y312=idx[run,t+312],predictions=r['predictions']))
assert all(any(r['run']==g for r in rows) for g in runs)
def score(y,q):
    assert 0<q<1 and 0<=y<=1
    return (-y*math.log(q)-(1-y)*math.log1p(-q),(q-y)**2,q-y)
result=dict(input_sha256=sha,rows=rows,scores={},contrasts={})
for h in (156,312):
    by={m:{g:[score(r[f'y{h}'],r['predictions'][m]) for r in rows if r['run']==g] for g in runs} for m in models}
    scores={m:{g:dict(zip(('log_loss','mse','bias'),map(mean,zip(*by[m][g])))) for g in runs} for m in models}
    result['scores'][h]={m:dict(per_run=scores[m],equal_run={k:mean(scores[m][g][k] for g in runs) for k in ('log_loss','mse','bias')}) for m in models}
    result['contrasts'][h]={}
    for a,b in [('persistence','history_loss_step'),('history_loss_step','static'),('static','velocity'),('velocity','acceleration'),('persistence','acceleration')]:
        per={g:scores[a][g]['log_loss']-scores[b][g]['log_loss'] for g in runs}
        draws=[mean(per[g] for g in sample) for sample in itertools.product(runs,repeat=len(runs))]
        result['contrasts'][h][a+' minus '+b]=dict(per_run=per,mean=mean(per.values()),draws=draws,range=[min(draws),max(draws)])
# Independent identity: fractional LL is affine in the observed target, all predictions fixed.
checks=[]
for r in rows:
    for a in models:
        q=r['predictions'][a]; delta=r['y312']-r['y156']
        checks.append(abs(score(r['y312'],q)[0]-score(r['y156'],q)[0]-delta*math.log((1-q)/q)))
result['max_affine_identity_error']=max(checks); assert max(checks)<1e-14
Path(sys.argv[2]).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
