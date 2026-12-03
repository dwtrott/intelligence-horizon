"""Exploratory sustained raw-score transition audit; no refit or novel-capability claim.
Usage: python ada_item_emergence_audit.py /path/to/archives output.json
"""
import hashlib, json, math, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import binom

ARCHIVES = {
    '15562140459': '120629ba4a422d5c5d1dbf12474169aa8a2622d0498d67a53af8f34616f0dca0',
    '15561622115': 'c4a47071ebb3e96f27eef13f6c91fab2364747fb7ed296761d79c0931101cf2a',
}

def main(directory, output):
    rows, tests = [], []
    models = ('persistence', 'step', 'energy_acceleration')
    # Fixed levels: p<=.10 in three past checkpoints, p>=.50 at both future checkpoints.
    # Strict statistical alternatives p<.10 and p>.50; intersection-union test.
    low = binom.cdf(np.arange(65), 64, .10)
    high = binom.sf(np.arange(65)-1, 64, .50)
    for aid, digest in ARCHIVES.items():
        path = Path(directory) / ('github-actions-artifact-' + aid + '.zip')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read('heldout.json'))
        assert data['fit_blob'] == 'c43460c85c12fc7e02ee1a435135670d8d3ba311'
        panel, ids = {}, None
        for name, f in data['files'].items():
            run, task, step, _ = name.split('/')
            assert run == data['run']
            if task != 'olympiadbench': continue
            keys = sorted(f['counts'])
            if ids is None: ids = keys
            assert ids == keys and len(ids) == 675 and f['n'] == 64
            c = np.array([f['counts'][k] for k in ids]); assert np.all((c>=0)&(c<=64))
            panel[int(step.split('_')[-1])] = c
        assert [r['origin'] for r in data['rows']] == list(range(550,901,50))
        for r in data['rows']:
            o = r['origin']; assert r['destination'] == o+100
            past = np.stack([panel[t] for t in (o-100,o-50,o)])
            future = np.stack([panel[t] for t in (o+50,o+100)])
            at_risk = (past<=6).all(axis=0)
            observed = at_risk & (future>=32).all(axis=0)
            pvals = np.maximum(low[past].max(axis=0), high[future].max(axis=0))
            for i, p in enumerate(pvals):
                tests.append((float(p),run,o,ids[i],past[:,i].tolist(),future[:,i].tolist()))
            base = (past[-1]+.5)/65; a = past[-1].mean()/64; y = future[-1]/64
            assert abs(a-r['features']['target'])<1e-12
            metrics = {}
            for m in models:
                q = r['predictions'][m]; shift = math.log(q/(1-q))-math.log(a/(1-a))
                pred = 1/(1+np.exp(-np.log(base/(1-base))-shift))
                ll = -y*np.log(pred)-(1-y)*np.log1p(-pred)
                metrics[m] = dict(loss_sum=float(ll[at_risk].sum()), bias_sum=float((pred-y)[at_risk].sum()))
            rows.append(dict(run=run,origin=o,at_risk=int(at_risk.sum()),observed=int(observed.sum()),observed_ids=[ids[i] for i in np.flatnonzero(observed)],metrics=metrics))
    # Holm over every item/origin, NOT just the selected at-risk or observed subset.
    tests.sort(); rejected=[]; adjusted=0.
    for k,(p,run,o,i,past,future) in enumerate(tests):
        adjusted=max(adjusted,min(1.,p*(len(tests)-k)))
        if adjusted>.05: break
        rejected.append(dict(run=run,origin=o,item=i,past=past,future=future,p=p,holm=adjusted))
    def summary(rs):
        n=sum(r['at_risk'] for r in rs)
        return dict(at_risk=n,observed=sum(r['observed'] for r in rs),unique_observed=len({(r['run'],i) for r in rs for i in r['observed_ids']}),metrics={m:dict(log_loss=sum(r['metrics'][m]['loss_sum'] for r in rs)/n,bias=sum(r['metrics'][m]['bias_sum'] for r in rs)/n) for m in models})
    groups={'all':rows,'strict_disjoint':[r for r in rows if r['origin'] in (550,900)]}
    groups.update({run:[r for r in rows if r['run']==run] for run in sorted({r['run'] for r in rows})})
    result=dict(archive_sha256=ARCHIVES,tests=len(tests),min_p=tests[0][0],min_holm=min(1.,tests[0][0]*len(tests)),rejected=rejected,summary={k:summary(v) for k,v in groups.items()},rows=rows,warning='Post-hoc exploratory raw-score proxy. Holm controls multiplicity if marginal binomial tests valid; within-checkpoint independent sampling unverified. Repeated origins/items not independent. No event model or new fit; conditional item log loss is not event log loss.')
    Path(output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
