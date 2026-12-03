"""Replay frozen Smol predictions with delayed-feedback mixtures; stdlib only."""
import hashlib, itertools, json, math, sys
from pathlib import Path

SOURCES = {
    'attention': ('smol_attention_results.json','83d90ac91a0c2a22dfd6c67f5306617f451edf482ac2e9e2afd333767d654758',60,['target_history','static_precursor','velocity','acceleration']),
    'lr': ('smol_lr_transfer_results.json','80a0fb0a45453daf3c965db2f679be3b59db56a09468f0f6d8a4a11e18ddfcca',13,['anchored_history','anchored_static','anchored_velocity','anchored_acceleration']),
}
def loss(p,y):
    assert 0 < p < 1 and 0 <= y <= 1
    return -y*math.log(p)-(1-y)*math.log1p(-p)
def mixture(rows, names, adaptive):
    prior=[.5]+[.5/(len(names)-1)]*(len(names)-1)
    lanes=[]; forecasts=[]
    for r in rows:
        assert r['start']<=r['origin']<r['end']
        eligible=[i for i,l in enumerate(lanes) if l['end']<r['origin']]
        if eligible:
            i=eligible[0]; lane=lanes[i]
            if adaptive:
                lane['w']=[w*math.exp(-loss(p,lane['y'])) for w,p in zip(lane['w'],lane['p'])]
                z=sum(lane['w']); lane['w']=[w/z for w in lane['w']]
            lane['updates']+=1
        else:
            i=len(lanes); lane={'w':prior[:],'updates':0,'sum':[0.]*len(names),'mix':0.}; lanes.append(lane)
        ps=[r['pred'][n] for n in names]; q=sum(w*p for w,p in zip(lane['w'],ps)); y=r['y']
        forecasts.append({'p':q,'lane':i,'updates':lane['updates'],'weights':lane['w'][:]})
        lane['sum']=[s+loss(p,y) for s,p in zip(lane['sum'],ps)]; lane['mix']+=loss(q,y)
        lane.update(end=r['end'],y=y,p=ps)
    if adaptive:
        assert all(l['mix']-s<=-math.log(w)+1e-12 for l in lanes for s,w in zip(l['sum'],prior))
    return forecasts, lanes

def metrics(rows,name):
    n=len(rows); e=[r['pred'][name]-r['y'] for r in rows]
    return dict(n=n,log_loss=sum(loss(r['pred'][name],r['y']) for r in rows)/n,mse=sum(x*x for x in e)/n,bias=sum(e)/n,ece=sum(abs(sum(x for x,r in zip(e,rows) if min(9,int(10*r['pred'][name]))==b)) for b in range(10))/n)

def audit(rows, experts):
    runs=sorted({r['run'] for r in rows}); pooled=[]; disjoint=[]; diagnostics={}; checks=0
    methods=['persistence']+experts
    for run in runs:
        rr=sorted([dict(r,pred=dict(r['pred'])) for r in rows if r['run']==run],key=lambda r:r['origin'])
        assert len({r['origin'] for r in rr})==len(rr)
        diagnostics[run]={}
        for k in range(1,5):
            names=['persistence']+experts[:k]
            for adaptive in (False,True):
                label=('adaptive_' if adaptive else 'fixed_')+str(k)
                if label not in methods: methods.append(label)
                fs,lanes=mixture(rr,names,adaptive)
                for r,f in zip(rr,fs): r['pred'][label]=f['p']; r.setdefault('mixtures',{})[label]=f
                if adaptive:
                    for idx,r in enumerate(rr):
                        changed=[dict(t,y=1-t['y']) if t['end']>=r['origin'] else t for t in rr]
                        alt,_=mixture(changed,names,True)
                        assert abs(alt[idx]['p']-fs[idx]['p'])<1e-14; checks+=1
                    diagnostics[run][label]={'lanes':len(lanes),'forecasts_with_feedback':sum(f['updates']>0 for f in fs),'regret_vs_persistence':sum(l['mix']-l['sum'][0] for l in lanes),'regret_bound_vs_persistence':len(lanes)*math.log(2)}
        pooled+=rr; last=-1
        for r in rr:
            if r['start']>last: disjoint.append(r); last=r['end']
    per_run={run:{m:metrics([r for r in pooled if r['run']==run],m) for m in methods} for run in runs}
    contrasts={}
    for a,b in [('persistence','adaptive_4'),('fixed_4','adaptive_4'),('adaptive_1','adaptive_2'),('adaptive_2','adaptive_3'),('adaptive_3','adaptive_4')]:
        ds=[per_run[r][a]['log_loss']-per_run[r][b]['log_loss'] for r in runs]
        boot=sorted(sum(t)/len(runs) for t in itertools.product(ds,repeat=len(runs)))
        contrasts[a+' minus '+b]={'pooled':metrics(pooled,a)['log_loss']-metrics(pooled,b)['log_loss'],'disjoint':metrics(disjoint,a)['log_loss']-metrics(disjoint,b)['log_loss'],'equal_run_mean':sum(ds)/len(ds),'run_deltas':dict(zip(runs,ds)),'exact_discrete_95_descriptive':[boot[int(.025*(len(boot)-1))],boot[math.ceil(.975*(len(boot)-1))]]}
    return dict(pooled={m:metrics(pooled,m) for m in methods},disjoint={m:metrics(disjoint,m) for m in methods},per_run=per_run,contrasts=contrasts,diagnostics=diagnostics,causality_checks=checks,forecasts=pooled)

def main():
    root=Path(sys.argv[1]); output=Path(sys.argv[2]); result={}
    for label,(name,digest,n,experts) in SOURCES.items():
        raw=(root/name).read_bytes(); assert hashlib.sha256(raw).hexdigest()==digest
        rows=json.loads(raw)['forecasts']; assert len(rows)==n
        result[label]=dict(source_sha256=digest,**audit(rows,experts))
    output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
if __name__=='__main__': main()
