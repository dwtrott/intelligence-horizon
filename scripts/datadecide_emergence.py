"""Predeclared DataDecide ARC-Challenge threshold-event feasibility/backtest.
Run: python scripts/datadecide_emergence.py output.json
The estimand is confirmation at an observed checkpoint, not latent capability.
"""
import collections
import json
import math
import pathlib
import sys
import numpy as np
from datadecide_backtest import collect, features, fit, TRAIN, TEST, REV, SHAS

HORIZON = 10
CUTOFF = 50
THRESHOLDS = (.40, .50)
# Predeclared feasibility gate: count trajectories, not overlapping origins.
MIN_CLASS_RUNS = 5

def event_label(h, i, threshold, limit):
    """Return 1/0/None; never resolve with observations after split limit.
    Confirmation is the second of two consecutive observed assessments.
    """
    deadline = h[i]["x"] + HORIZON
    if deadline > limit:
        return None
    prev = False  # origin is strictly below threshold
    for r in h[i+1:]:
        if r["x"] > limit:
            break
        if r["x"] > deadline:
            return 0  # observed follow-up through deadline, no confirmation by it
        above = r["scores"][0] >= threshold
        if above and prev:
            return 1
        prev = above
        if r["x"] == deadline:
            return 0
    return None

def selftest():
    def h(xs, ys):
        return [{"x":x,"scores":[y]} for x,y in zip(xs,ys)]
    assert event_label(h([0,4,8],[.3,.4,.41]),0,.4,50)==1
    assert event_label(h([0,4,11],[.3,.4,.41]),0,.4,50)==0
    assert event_label(h([0,4,8],[.3,.4,.39]),0,.4,50) is None
    assert event_label(h([0,4,10],[.3,.4,.39]),0,.4,50)==0
    assert event_label(h([44,48,50,54],[.3,.4,.41,.42]),0,.4,50) is None
    # Follow-up after training cutoff cannot certify a negative.
    assert event_label(h([38,42,47,51],[.3,.4,.39,.3]),0,.4,50) is None

def make_risk(runs, threshold):
    out={"train":[],"test":[]}
    coverage=collections.defaultdict(collections.Counter)
    gaps=collections.defaultdict(list)
    for run,h in sorted(runs.items()):
        h=sorted(h,key=lambda r:r["step"])
        group=f"{run[0]}:{run[1]}"
        c=coverage[group]; c["trajectories"]+=1
        if any(a["x"]>=b["x"] for a,b in zip(h,h[1:])):
            c["nonmonotonic"]+=1; continue
        gaps[group].extend(b["x"]-a["x"] for a,b in zip(h,h[1:]))
        if h[0]["scores"][0]>=threshold:
            c["already_above_at_first"]+=1
        if any(a["scores"][0]>=threshold and b["scores"][0]>=threshold for a,b in zip(h,h[1:])):
            c["ever_confirmed_trajectory"]+=1
        if any(r["scores"][0]>=threshold for r in h):
            c["ever_single_crossing_trajectory"]+=1
        crossed=False
        for i,o in enumerate(h):
            crossed=crossed or o["scores"][0]>=threshold
            if i<3 or crossed: continue
            if run[0] in TRAIN and o["x"]+HORIZON<=CUTOFF:
                split,limit="train",CUTOFF
            elif run[0]==TEST and o["x"]>=CUTOFF:
                split,limit="test",math.inf
            else: continue
            c[split+"_at_risk_origins"]+=1
            y=event_label(h,i,threshold,limit)
            if y is None:
                c[split+"_censored"]+=1; continue
            c[split+"_positive" if y else split+"_negative"]+=1
            slope,curve=features(h,i)
            s2,c2=features(h[:i+1],i)
            assert np.array_equal(slope,s2) and np.array_equal(curve,c2)
            base=[math.log1p(o["compute"]),math.log(o["size"]),o["x"]]
            score=o["scores"][0]
            hist=base+[score,slope[0],curve[0]]
            static=hist+o["scores"][1:]
            out[split].append({"run":list(run),"size":o["size"],"origin_step":o["step"],
                "origin_x":o["x"],"y":y,"compute":base,"history":hist,"static":static,
                "velocity":static+list(slope[1:]),
                "acceleration":static+list(slope[1:])+list(curve[1:])})
    return out,{k:dict(v) for k,v in coverage.items()},{k:np.quantile(v,[0,.5,1]).tolist() for k,v in gaps.items() if v}

def class_runs(rows):
    return {str(y):len({tuple(r["run"]) for r in rows if r["y"]==y}) for y in (0,1)}

def evaluate(rows, predictions):
    y=np.array([r["y"] for r in rows])
    p=np.array(predictions); q=np.clip(p,1e-8,1-1e-8)
    ll=-y*np.log(q)-(1-y)*np.log1p(-q); bs=(y-p)**2
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows): groups[tuple(r["run"])].append(i)
    bysize=collections.defaultdict(list)
    for run,idx in groups.items():
        bysize[rows[idx[0]]["size"]].append([float(ll[idx].mean()),float(bs[idx].mean())])
    means={str(k):np.mean(v,axis=0).tolist() for k,v in sorted(bysize.items())}
    overall=np.mean(list(means.values()),axis=0).tolist()
    bins=[]
    for i in range(10):
        mask=np.minimum(9,np.floor(p*10))==i
        if mask.any(): bins.append({"bin":i,"n":int(mask.sum()),"p":float(p[mask].mean()),"y":float(y[mask].mean())})
    return {"logloss":overall[0],"brier":overall[1],"by_size_logloss_brier":means,"calibration_pooled":bins}

def main():
    selftest()
    runs,counts=collect()
    # Refuse to silently bridge missing precursor checkpoints in the target sequence.
    if any(counts.get(k,0) for k in ("incomplete","inconsistent_metadata","conflicting_checkpoints")):
        raise RuntimeError("Incomplete joint panel; target-only schedule required: "+str(counts))
    result={"revision":REV,"sha256":SHAS,"collection":counts,"horizon":HORIZON,
        "minimum_distinct_trajectories_per_class":MIN_CLASS_RUNS,"thresholds":{},
        "limitations":"Observed confirmation only; left truncation before first released checkpoint; complete-case and administrative censoring; shared training suite; size-bootstrap descriptive; not evidence of genuinely novel intelligence."}
    for threshold in THRESHOLDS:
        out,coverage,gaps=make_risk(runs,threshold)
        train,test=out["train"],out["test"]
        gate={k:class_runs(v) for k,v in out.items()}
        r={"coverage":coverage,"gap_min_median_max":gaps,"class_trajectory_counts":gate,
           "origin_counts":{k:dict(collections.Counter(str(a["y"]) for a in v)) for k,v in out.items()}}
        result["thresholds"][str(threshold)]=r
        if min(int(n) for v in gate.values() for n in v.values())<MIN_CLASS_RUNS:
            r["status"]="insufficient_distinct_class_trajectories"
            continue
        groups=collections.defaultdict(list)
        for a in train: groups[tuple(a["run"])].append(a["y"])
        hazard=(sum(np.mean(v) for v in groups.values())+.5)/(len(groups)+1)
        preds={"hazard":[hazard]*len(test),"persistence":[0.]*len(test)}
        for key in ["compute","history","static","velocity","acceleration"]:
            preds[key]=fit(train,test,key)
        scores={k:evaluate(test,v) for k,v in preds.items()}
        rng=np.random.default_rng(42)
        comparisons={}
        for a,b in [("hazard","history"),("history","static"),("static","velocity"),("velocity","acceleration"),("hazard","acceleration")]:
            v=np.array([s[0]-scores[b]["by_size_logloss_brier"][k][0] for k,s in scores[a]["by_size_logloss_brier"].items()])
            boot=v[rng.integers(0,len(v),(20000,len(v)))].mean(axis=1)
            comparisons[a+" minus "+b]={"mean":float(v.mean()),"size_bootstrap_95":np.quantile(boot,[.025,.975]).tolist()}
        r.update(status="evaluated",scores=scores,comparisons=comparisons,predictions=[dict(a,**{k+"_p":v[i] for k,v in preds.items()}) for i,a in enumerate(test)])
    pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "emergence.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:{a:b for a,b in v.items() if a not in ("coverage","gap_min_median_max","predictions","scores")} for k,v in result["thresholds"].items()},indent=2))
if __name__=="__main__": main()
