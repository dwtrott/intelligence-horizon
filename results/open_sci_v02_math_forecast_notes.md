# Open-sci-ref 0.02 mathematical forecasting: executed 2026-12-02

## Frozen provenance
- Metadata-only commit 775e6d540bf2845b10b0c7507f5deb087b92babc; run 46859037178 job 143383100203 artifact 15591688654. ZIP SHA256 d24c750a5ff82b9501468237b9b65d6057f7ff27930fbe87f5dee63861183c5a; downloaded manifest SHA256 0e5024958460895c52a6915412ff4f1923cad7f4ecaac16d94f82a44301f7c4c. Exact five-shot accuracy keys college, high school, elementary mathematics and LAMBADA perplexity 0-shot. No outcomes parsed. 24 runs, zero duplicate matched checkpoints, 227 train / 89 constant-LR / 166 cooldown test origins; coordinates and folds identical to ARC manifest, independently verified locally.
- Model freeze 686551442710beeb2a73be1da215c9e650f2c9dc; successful run 46859199088 job 143383664901 artifact 15592947595, ZIP SHA256 ba2712d38f33a81d411485a9626605b93c413f266d1f36e41cdf516a1d49deb0 (matches GitHub digest), JSON SHA256 74fbe1ac53fe19e37a30e49b6121c01ea230d0359350130881f0cec3e03761f4. Source pinned as in ARC experiment; manifest hash asserted before parsing target/precursor outcomes. No tuning. Same 24B +/-2B horizon, five origin-available checkpoints, one-sided quadratic actual token coordinates, equal run weights, ridge 1, jointly excluded size and corpus and strict temporal separation; average elementary and high school precursor. Known schedule covariates included but no trained cooldown response. Full predictions and coefficients in artifact.
- Local independent BFGS replay and metric reconstruction: 240 fits, 255 unique forecasts, max gradient 2.51e-9, max prediction replay error 4.16e-16, max BFGS prediction difference 1.52e-8, metric discrepancy 2.22e-16. Recomputed target derivatives and geometry from archived target histories; independently checked event counts. Two executions byte-identical; verification JSON SHA256 cfd80bd0fe4956d5ac94e85e56e1e537d2ed637c4ccefdcf6f2a728202e25769. No independent upstream raw-feature reconstruction; local DNS unavailable.

## Frozen primary results (equal-run log loss)
| Model | Constant LR | Cooldown | All |
|---|---:|---:|---:|
| Loss proxy | .585035405 | .581906489 | .583276277 |
| Loss + compute proxy | .585522532 | .582516987 | .583874088 |
| Target history | .585638085 | .582908958 | .584178641 |
| Static precursors | .585565307 | .582831348 | .584100516 |
| Velocity | .585772104 | .583298871 | .584480948 |
| Curvature | .585737202 | .583281050 | .584456871 |
| Persistence | .586844967 | .583533611 | .584944566 |
| Anchored curvature | .585925658 | .583469726 | .584648245 |

Pooled static->velocity improvement -0.000380432 (size bootstrap [-.000713922,-.000169119], corpus [-.000678465,-.000171902]); velocity->curvature +.000024077 (size [-.000102560,.000189239], corpus [-.000134557,.000181720]). Constant LR static->velocity -.000206797 (size [-.000322032,-.000086410]); velocity->curvature +.000034903 (size [-.000030852,.000098615]); both derivative contrasts fail to establish advantage over static. Full curvature beats persistence overall by .000487695 but both cluster ranges cross zero; constant LR +.001107765 (size [.000091165,.002546102]); cooldown +.000252562 (size [-.001142895,.001858299]). All-disjoint 48 origins static->velocity -.000123793, velocity->curvature -.000029413; constant-disjoint 24 origins velocity increment reverses to +.000092804 but curvature increment reverses to -.000198089. Loss proxy remains best of frozen primary models in all splits, including disjoint.

All pooled ECE: persistence .0215652, curvature .0259539, static .0238511, loss .00558995. Squared score errors respectively .00229393, .00207055, .00193965, .00164785. Pooled curvature vs persistence by size: +.000433447 (130M), +.000636697 (400M), +.001707620 (1.3B), -.000826986 (1.7B); not monotonic. Static beats curvature at every size. Constant LR same-direction velocity degradation as pooled, in contrast to matched-coordinate ARC. This demonstrates target dependence, not a causal noise explanation.

## Frozen event feasibility (no event model fitted)
Before scores: all five college math historical checkpoints <=30%, destination >=50%; single crossing only, no claim of sustained emergence. Of 255 held-out origins, 121 satisfy weak history (20 runs), zero crossings; constant 53, cooldown 68. This cohort cannot evaluate event discrimination. Observed held-out target range .18-.38, equal-run mean .269677; near multiple-choice chance. Zero events does not prove general impossibility.

## Exploratory near-chance controls (after outcome inspection)
No parameters chosen on held-out data. Chance=.25; training mean from each fold's earlier destinations, equal run weights; history mean of five origin-available scores. Two local executions byte-identical, JSON SHA256 8f5e35dc836714584f0978ce203b004d9052b1762e04a4a53d0187acf259823c.

| Model | Constant LR | Cooldown | All | All ECE |
|---|---:|---:|---:|---:|
| Five-checkpoint history mean | .584374470 | .581054834 | .582507386 | .005841162 |
| Training mean | .585143694 | .581818960 | .583252630 | .000045755 |
| Chance | .585985826 | .582400077 | .583952746 | .019677189 |
| Persistence | .586844967 | .583533611 | .584944566 | .021565236 |

History averaging improves over persistence by .002437179 (size cluster descriptive range [.001823027,.003051332], corpus [.001907603,.002977449]); better than every frozen fitted model. Even chance beats full curvature overall. These are exploratory controls on inspected targets, not a new independent test. Next independent experiment must freeze chance and history averaging alongside existing baselines, and target a capable family with repeated free-response math scores, rather than further optimization of this panel. OLMo 3 model cards publish SFT/DPO/RL endpoints but three distinct stages are not enough for five-point derivative inference.

## Reproduction
Download the run artifact https://github.com/dwtrott/intelligence-horizon/actions/runs/46859199088/artifacts/15592947595, extract the JSON, run the following script with the JSON input and output paths. This code was executed locally; Git blob of standalone script 115de5efa651a8aed85170eb40084d6b6f29e07b. Primary raw reconstruction is in .github/workflows/open-sci-v02-math-forecast.yml.

```python
#!/usr/bin/env python3
"""Exploratory near-chance controls; frozen predictions unchanged."""
import hashlib, json, pathlib, sys
from collections import Counter
import numpy as np

def ll(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def weights(rows):
    c=Counter(r['run'] for r in rows)
    return np.array([1/(len(c)*c[r['run']]) for r in rows])

def main(source,output):
    raw=pathlib.Path(source).read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='74fbe1ac53fe19e37a30e49b6121c01ea230d0359350130881f0cec3e03761f4'
    d=json.loads(raw); tr=d['training']; te=d['forecasts']
    for r in te:
        t=[x for x in tr if x['size']!=r['size'] and x['corpus']!=r['corpus']]
        assert max(x['destination'] for x in t)<min(r['history'])
        r['pred'].update(chance=.25,training_mean=float(weights(t)@np.array([x['y'] for x in t])),history_mean=float(np.mean(r['target_history'])))
    groups={'all':te,'constant':[r for r in te if r['phase']=='test_constant'],'cooldown':[r for r in te if r['phase']=='test_cooldown']}
    out={}
    for g,rr in groups.items():
        w=weights(rr); y=np.array([r['y'] for r in rr]); out[g]={}
        for k in ['chance','training_mean','history_mean','loss','persistence','static','curvature']:
            p=np.array([r['pred'][k] for r in rr]); l=ll(y,p)
            ece=sum(abs(float(w[m]@(p[m]-y[m]))) for j in range(10) for m in [(p>=j/10)&(p< (j+1)/10 if j<9 else p<=1)])
            delta=ll(y,np.array([r['pred']['persistence'] for r in rr]))-l
            result=dict(log_loss=float(w@l),squared_score_error=float(w@((p-y)**2)),bias=float(w@(p-y)),ece10=ece,improvement_over_persistence=float(w@delta))
            for label in ['size','corpus']:
                cluster=[]
                for key in sorted({r[label] for r in rr}):
                    ids=[i for i,r in enumerate(rr) if r[label]==key]; cluster.append(float(weights([rr[i] for i in ids])@delta[ids]))
                rng=np.random.default_rng(20261202); b=np.array(cluster)[rng.integers(0,len(cluster),size=(5000,len(cluster)))].mean(axis=1)
                result[label+'_descriptive_95']=np.quantile(b,[.025,.975]).tolist()
            out[g][k]=result
        out[g]['target_range']=[float(y.min()),float(y.max())]
        out[g]['target_mean']=float(w@y)
    pathlib.Path(output).write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
```

Limitations: shared model family/corpus/test items and overlapping training fits; size/corpus bootstrap descriptive not population CI. Same source as previous ARC, new target outcomes, not an independent family relative to ARC. Multiple-choice math scores do not demonstrate proof ability. LAMBADA is a proxy, 6NT nominal compute, no per-item correlated-error correction. No paid compute requested; existing PR workflows triggered as well. No tuning after held-out analysis.
