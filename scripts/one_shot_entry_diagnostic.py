import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np

def main(src, out):
    raw = Path(src).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'b41769ddd0175dba2708ead2f04dae1e5542614e5fd86bdc78ca9d41a2f575ab'
    d = json.loads(raw)
    assert len(d['train']) == 56 and len(d['test']) == 61
    result = {}
    for event, reduce in [('entry', np.any), ('two_above', np.all)]:
        mask = np.array([r['history'][-1] < .25 for r in d['test']])
        rows = [r for r, keep in zip(d['test'], mask) if keep]
        train = [r for r in d['train'] if r['history'][-1] < .25]
        y = reduce(np.array([r['future'] for r in rows]) >= .25, axis=1).astype(int)
        runs = sorted({r['run'] for r in rows})
        group = [np.array([r['run'] == run for r in rows]) for run in runs]
        boot = np.array(list(itertools.product(range(len(runs)), repeat=len(runs))))
        def agg(x): return np.array([np.mean(x[g]) for g in group])
        scores = {}; losses = {}
        for name, model in d['models'].items():
            pred = np.array(model['future_predictions']); residual = np.array(model['residuals'])
            assert pred.shape == (61, 2) and residual.shape == (56, 2) and np.all((pred > 0) & (pred < 1))
            paths = np.clip(pred[mask, None, :] + residual[None, :, :], 0, 1) >= .25
            u, v = paths.mean(axis=1).T
            rawp = reduce(paths, axis=2).mean(axis=1)
            lo, hi = (np.maximum(u, v), np.minimum(1, u+v)) if event == 'entry' else (np.maximum(0, u+v-1), np.minimum(u,v))
            assert np.all(lo <= rawp + 1e-12) and np.all(rawp <= hi + 1e-12)
            p = (56*rawp+.5)/57
            assert np.allclose(p, [(sum(reduce(a, axis=1))+.5)/57 for a in paths])
            l = -y*np.log(p)-(1-y)*np.log1p(-p); losses[name] = agg(l)
            bins = []
            for a,b in zip([0,.1,.25,.5,.75],[.1,.25,.5,.75,1]):
                k=(p>=a)&(p<b)
                bins.append([a,b,int(k.sum()),float(p[k].mean()) if k.any() else None,float(y[k].mean()) if k.any() else None])
            scores[name] = dict(logloss=float(agg(l).mean()), brier=float(agg((p-y)**2).mean()), bias=float(agg(p-y).mean()), mean_p=float(agg(p).mean()), mean_bound_width=float(agg(hi-lo).mean()), bins_origin_weighted=bins, probabilities=p.tolist(), raw_bounds=np.column_stack([lo,hi]).tolist())
        contrasts = {}
        for a,b in [('static','velocity'),('velocity','acceleration'),('persistence','average'),('persistence','velocity')]:
            diff=losses[a]-losses[b]
            contrasts[a+'->'+b]=dict(improvement=float(diff.mean()), interval=np.percentile(diff[boot].mean(axis=1),[2.5,97.5]).tolist(), positive_runs=int((diff>0).sum()))
        result[event]=dict(train_n=len(train),train_positive=int(reduce(np.array([r['future'] for r in train])>=.25,axis=1).sum()),test_n=len(rows),test_positive=int(y.sum()),test_runs=len(runs),event_rate=float(agg(y).mean()),run_counts=[[r,int(g.sum()),int(y[g].sum())] for r,g in zip(runs,group)],bootstrap_replicates=len(boot),scores=scores,contrasts=contrasts,coordinates=[[r['run'],r['origin'],int(z)] for r,z in zip(rows,y)])
    Path(out).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__ == '__main__': main(*sys.argv[1:])
