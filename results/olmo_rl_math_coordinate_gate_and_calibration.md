# OLMo RL math coordinate gate and retrospective calibration audit (2026-12-02 UTC)

## New source acquisition

The anonymous public report-project metadata workflow completed: [run 46951772486](https://github.com/dwtrott/intelligence-horizon/actions/runs/46951772486), [artifact 15645175767](https://github.com/dwtrott/intelligence-horizon/actions/runs/46951772486/artifacts/15645175767), ZIP SHA256 a4abbe3037dc40a2b715cb49b5ca0b3dce74685317c9bbe274018ea466143bfa (runner-reported, not locally downloaded). All five projects accessible, respectively 5, 2, 8, 4, 3 run records. Three 7B RL-Zero math records expose AIME pass@1 fields; two also expose MATH-500. One is explicitly named restart2k; do not infer independent lineage or stitch.

The score-blind coordinate gate was committed before acquisition at 8d1f0b88a3433a51daea02cda681cb29d13d79cc. [Run 46959725371](https://github.com/dwtrott/intelligence-horizon/actions/runs/46959725371) completed successfully, job 143743995070, [artifact 15647627317](https://github.com/dwtrott/intelligence-horizon/actions/runs/46959725371/artifacts/15647627317), runner-reported ZIP SHA256 3725e64e8366e9ede995ffd80bab49df5001f8f4b4fde4366455456ff2287e12.

| Run | AIME24 | AIME25 | MATH500 | Joint logged _step coordinates | Gate |
|---|---:|---:|---:|---:|---|
| kl07u3lf | 5 | 8 | 7 | 0 | fail |
| ydkgbnai | 6 | 8 | 8 | 0 | fail |
| zim8gcyv | 21 | 21 | not logged under selected key | 0 (AIME and counts) | fail |

Counts reproduced at sampledHistory budgets 500 and 3000. Training-control coordinates at higher budget: 980, 987, 2000. Stable sparse samples are not proof of exhaustive acquisition. All queries returned successfully; no numerical benchmark scores retained. Screening requires at least 12 common benchmark coordinates with MATH-500, not a frozen forecast split. A W&B _step may be a logging event rather than the evaluated model's training coordinate. Next: inspect logged checkpoint IDs, explicit evaluation/training step and evaluation generation protocol. Do not align by nearest _step, use late-arriving evaluation results before their availability, join restarts, or assume validation tokens are cumulative compute. The 32B report records do not expose the same benchmark keys. No new scale comparison or emergence claim.

## Post-hoc held-out calibration decomposition

Two locally available previously executed prediction archives were read, with no new fitting, all history endpoints <= forecast origins < destinations, and no duplicate (run, origin, destination) tuples. Two Python executions produced byte-identical JSON; the identity below was checked to 1e-14. Inputs:
- cross_domain_noise.json SHA256 3c23c2dbe484407081a9ee4cdfd08ebdbdda889c076ab63d6d84ebc6ca549652 (255 forecasts, 24 run labels).
- dynamic_loss_control.json SHA256 19e8be1336d9c51c25ddea390b14496da4a7c414ba5c6729c919b98130086377 (156 forecasts, 24 run labels).

For error e=p-y, MSE = E_r[(E[e|r])^2] + E_r[Var(e|r)], using observation weights. This is a retrospective error decomposition, not a legitimate estimate of attainable test-time recalibration. Pooled signed bias can cancel across run labels. Reported earlier primary scores use equal-run aggregation; the following MSE and absolute bias diagnostics use observation weights.

| Model | MSE | run-weighted absolute bias (pp) | fraction MSE from run bias |
|---|---:|---:|---:|
| Noise historical average | .0013512 | .84863 | .067993 |
| Noise raw acceleration | .0016020 | 1.81859 | .326132 |
| Noise adjusted acceleration | .0016919 | 1.98493 | .358250 |
| Dynamic-loss historical average | .0012910 | 1.45128 | .228196 |
| Dynamic-loss full acceleration | .0037334 | 4.49749 | .751586 |

For the noise experiment raw acceleration within-run error variance .0010795 versus .0012593 for average. For dynamic-loss full acceleration .0009274 versus .0009964 for average. Bias rather than within-run error variance explains excess MSE in these comparisons, not a causal finding. No test outcome used to adjust predictions.

Run-level contrast (log loss improvement, positive favors second model; equal-run mean; observation-weighted leave-one-run-out range):
- Noise raw velocity -> raw acceleration: +.0004373; 22/24 positive; [.0003960,.0004731].
- Noise average -> raw acceleration: -.0006407; 10/24 positive; [-.0007477,-.0003180].
- Dynamic-loss static -> velocity: +.0011962; 22/24 positive; [.0008161,.0012867].
- Dynamic-loss velocity -> acceleration: +.0000454; 15/24 positive; [-.0000174,.0001283].
- Dynamic-loss average -> full acceleration: -.0072295; 2/24 positive; [-.0077216,-.0059228].

Run labels share training recipes and overlapping fits. These are descriptive exclusion ranges, not confidence intervals. Do not interpret 22/24 as independent trials. New hypothesis: training-only calibration/shrinkage toward a historical anchor may reduce cross-run bias; validate on a new cohort, not tune on these outcomes.

Reproduce the key metrics using the archived individual prediction files (Python 3, standard library):
```python
import json, math, statistics as s
from collections import defaultdict
for name,key,models in [
    ('cross_domain_noise','new',['mean5','raw_v','raw_a','adj_a']),
    ('dynamic_loss_control','preds',['mean5','lossdyn_static','lossdyn_velocity','lossdyn_acceleration'])]:
    rows=json.load(open(name+'.json'))['forecasts']
    groups=defaultdict(list)
    for r in rows:
        assert max(r['history'])<=r['origin']<r['destination']
        groups[r['run']].append(r)
    assert len({(r['run'],r['origin'],r['destination']) for r in rows})==len(rows)
    for m in models:
        err=lambda r:r[key][m]-r['y']
        n=len(rows)
        mse=s.mean(err(r)**2 for r in rows)
        b2=sum(len(g)*s.mean(map(err,g))**2 for g in groups.values())/n
        within=sum(sum((err(r)-s.mean(map(err,g)))**2 for r in g) for g in groups.values())/n
        assert abs(mse-b2-within)<1e-14
        absbias=sum(len(g)*abs(s.mean(map(err,g))) for g in groups.values())/n
        print(name,m,mse,absbias,b2/mse,within)
    def ll(r,m):
        p,y=r[key][m],r['y']
        return -y*math.log(p)-(1-y)*math.log1p(-p)
    pairs=[('raw_v','raw_a'),('mean5','raw_a')] if key=='new' else [('lossdyn_static','lossdyn_velocity'),('lossdyn_velocity','lossdyn_acceleration'),('mean5','lossdyn_acceleration')]
    for a,b in pairs:
        vals=[(len(g),s.mean(ll(r,a)-ll(r,b) for r in g)) for g in groups.values()]
        excl=[sum(n*v for n,v in vals[:i]+vals[i+1:])/sum(n for n,v in vals[:i]+vals[i+1:]) for i in range(len(vals))]
        print(name,a,b,sum(v>0 for n,v in vals),s.mean(v for n,v in vals),min(excl),max(excl))
```

Separate CI observation: Ada early-item moment audit run 46951772121 failed its identity-or-estimator mismatch gate, retaining artifact 15645125862. Do not bypass gate. Artifact not independently inspected in this cycle. Local network DNS to api.wandb.ai failed; public CPU CI used for coordinate gate; no paid compute requested. PR commits also triggered other existing workflows; no new inference, grading, or model training performed.
