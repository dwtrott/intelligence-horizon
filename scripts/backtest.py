"""Pre-registered pilot: forecast ARC-challenge performance 10k steps ahead.
Fractional labels are observed benchmark accuracies, not individual item labels.
No future loss is used: A uses origin loss; B adds planned cumulative compute;
C adds origin precursor scores. D/E control for origin target performance.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

HORIZON = 10000
CUTOFF = 70000
TARGET = ("arc_challenge", "acc_norm")
LOSSES = {"wikitext": ("wikitext", "bits_per_byte"), "lambada": ("lambada_openai", "ppl")}
PRECURSORS = [("arc_easy", "acc_norm"), ("piqa", "acc_norm"), ("sciq", "acc_norm")]
FEATURES = {
    "A": ["loss"],
    "B": ["loss", "log_compute"],
    "C": ["loss", "log_compute", "arc_easy", "piqa", "sciq"],
    "D": ["loss", "log_compute", "origin_target"],
    "E": ["loss", "log_compute", "origin_target", "arc_easy", "piqa", "sciq"],
}
def size(model):
    match = re.search(r"pythia[-_](\d+(?:\.\d+)?)([mb])(?:$|[-_])", model.lower())
    if not match:
        raise ValueError(f"Unknown model size: {model}")
    return float(match[1]) * (1e6 if match[2] == "m" else 1e9)

def assemble(raw, shots, loss_kind="wikitext"):
    LOSS = LOSSES[loss_kind]
    selected = raw[(raw.shots == shots) & raw.model.str.fullmatch(r"pythia-(?:70m|160m|410m|1b|1\.4b|2\.8b|6\.9b|12b)(?:-deduped)?", case=False)]
    if selected.source_sha.nunique() != 1:
        raise ValueError("Expected one source revision")
    wide = selected.pivot(index=["model", "step"], columns=["task", "metric"], values="value")
    required = [LOSS, TARGET, *PRECURSORS]
    missing = [str(x) for x in required if x not in wide]
    if missing:
        raise ValueError(f"Missing required metrics {missing}; available {list(wide.columns)[:80]}")
    origin = wide[required].copy()
    origin.columns = ["loss", "origin_target", "arc_easy", "piqa", "sciq"]
    origin = origin.reset_index().rename(columns={"step":"origin_step"})
    future = wide[[TARGET]].copy()
    future.columns = ["y"]
    future = future.reset_index().rename(columns={"step":"target_step"})
    origin["target_step"] = origin.origin_step + HORIZON
    data = origin.merge(future, on=["model", "target_step"], validate="one_to_one")
    data = data.dropna().copy()
    data["size"] = data.model.map(size)
    # Approximate cumulative training FLOPs, using nominal parameter counts.
    data["log_compute"] = np.log(6 * data["size"] * data.target_step * 2097152)
    for c in ["origin_target", "arc_easy", "piqa", "sciq", "y"]:
        if not data[c].between(0,1).all():
            raise ValueError(f"Invalid accuracy: {c}")
    if not len(data) or (data.loss <= 0).any():
        raise ValueError("Empty panel or invalid bits per byte")
    if loss_kind == "lambada":
        data["loss"] = np.log(data.loss)  # Final-word prediction proxy, not general LM cross-entropy.
    return data

def fit(train, test, names):
    x = train[names].to_numpy()
    z = test[names].to_numpy()
    mu = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.
    x = np.column_stack([np.ones(len(x)), (x-mu)/std])
    z = np.column_stack([np.ones(len(z)), (z-mu)/std])
    y = train.y.to_numpy()
    # Give each training trajectory equal weight, fixed ridge penalty, no tuning.
    w = (1/train.groupby("model").model.transform("size")).to_numpy()
    w = w / w.sum()
    def objective(beta):
        t = x @ beta
        penalty = 0.01 * np.dot(beta[1:], beta[1:]) / 2
        value = np.dot(w, np.logaddexp(0,t)-y*t) + penalty
        grad = x.T @ (w*(expit(t)-y))
        grad[1:] += 0.01*beta[1:]
        return value, grad
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol":1e-8})
    if not result.success and np.linalg.norm(result.jac) > 1e-6:
        raise RuntimeError(result.message)
    return np.clip(expit(z @ result.x), 1e-8, 1-1e-8)

def scores(y,p):
    p = np.clip(p,1e-8,1-1e-8)
    return -y*np.log(p)-(1-y)*np.log1p(-p), y*(1-p)**2+(1-y)*p**2

def evaluate(data):
    frames = []
    # Both temporal extrapolation and unseen nominal size (both corpora) in every fold.
    for held in sorted(data["size"].unique()):
        train = data[(data["size"] != held) & (data.target_step <= CUTOFF)]
        test = data[(data["size"] == held) & (data.origin_step >= CUTOFF)].copy()
        if len(train) < 20 or not len(test):
            raise ValueError(f"Insufficient coverage for size {held}: train {len(train)}, test {len(test)}")
        assert train.target_step.max() <= test.origin_step.min()
        assert held not in train["size"].values
        for key,names in FEATURES.items():
            test[key] = fit(train,test,names)
        test["persistence"] = test.origin_target
        test["training_rows"] = len(train)
        frames.append(test)
    out = pd.concat(frames, ignore_index=True)
    keys = [*FEATURES, "persistence"]
    for key in keys:
        out[key+"_logloss"],out[key+"_brier"] = scores(out.y,out[key])
    # Equal weight by held-out nominal size, then trajectory.
    grouped = out.groupby(["size","model"])[[k+"_"+m for k in keys for m in ("logloss","brier")]].mean().groupby(level=0).mean()
    if len(grouped)<3:
        raise ValueError("Need at least three held-out sizes")
    rng = np.random.default_rng(42)
    result = {"rows":len(out), "size_groups":len(grouped), "horizon":HORIZON, "cutoff":CUTOFF,
              "scores":grouped.mean().to_dict(), "comparisons":{}, "calibration":{}}
    for a,b in [("B","C"),("D","E"),("persistence","C")]:
        d = (grouped[a+"_logloss"]-grouped[b+"_logloss"]).to_numpy()
        boot = rng.choice(d, size=(10000,len(d)), replace=True).mean(axis=1)
        result["comparisons"][a+" minus "+b] = {"mean":float(d.mean()),
            "size_bootstrap_95":np.quantile(boot,[.025,.975]).tolist(),
            "by_size":dict(zip(map(str,grouped.index),map(float,d)))}
    for key in keys:
        bins = pd.cut(out[key], np.linspace(0,1,11), include_lowest=True)
        result["calibration"][key] = [{"bin":str(i), "n":len(g),"predicted":float(g[key].mean()),"observed":float(g.y.mean())}
            for i,g in out.groupby(bins, observed=True)]
    return result,out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--shots",type=int,choices=[0,5],default=0)
    p.add_argument("--output",default="backtest")
    p.add_argument("--loss",choices=list(LOSSES),default="wikitext")
    args=p.parse_args()
    raw=pd.read_csv(args.csv)
    data=assemble(raw,args.shots,args.loss)
    result,out=evaluate(data)
    result.update({"source_sha":str(raw.source_sha.iloc[0]),"shots":args.shots,"loss_kind":args.loss,"eligible_rows":len(data),
                   "warning":"Exploratory proxy tasks; LAMBADA if selected is task-specific loss, not general pretraining loss; size bootstrap conditional on overlapping fits and shared data, not independent-family inference."})
    Path(args.output+".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    out.to_csv(args.output+"_predictions.csv",index=False)
    print(json.dumps({k:v for k,v in result.items() if k!="calibration"},indent=2))
if __name__=="__main__":
    main()
