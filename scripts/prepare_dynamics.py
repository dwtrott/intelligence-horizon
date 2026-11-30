"""Convert normalized upstream metrics to wide zero-shot dynamics panel."""
import argparse
import re
import subprocess
from pathlib import Path
import pandas as pd

METRICS = {
    ("lambada_openai", "ppl"): "lambada_ppl",
    ("arc_challenge", "acc_norm"): "arc_challenge",
    ("arc_easy", "acc_norm"): "arc_easy",
    ("piqa", "acc_norm"): "piqa",
    ("sciq", "acc_norm"): "sciq",
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("upstream")
    p.add_argument("output")
    args = p.parse_args()
    raw = pd.read_csv(args.csv)
    sha = subprocess.check_output(["git","-C",args.upstream,"rev-parse","HEAD"],text=True).strip()
    raw = raw[(raw.shots == 0) & raw.model.str.fullmatch(
        r"pythia-(?:70m|160m|410m|1b|1\.4b|2\.8b|6\.9b|12b)(?:-deduped)?")]
    raw = raw[raw.apply(lambda r: (r.task,r.metric) in METRICS, axis=1)].copy()
    if set(raw.source_sha) != {sha}:
        raise ValueError("Source revision mismatch")
    raw["name"] = [METRICS[(t,m)] for t,m in zip(raw.task,raw.metric)]
    wide = raw.pivot(index=["model","step"],columns="name",values="value")
    if not set(METRICS.values()).issubset(wide.columns):
        raise ValueError("Missing metric")
    wide = wide[list(METRICS.values())].dropna().reset_index()
    tree = subprocess.check_output(["git","-C",args.upstream,"ls-tree","-r",sha,"evals/pythia-v1"],text=True)
    blobs = {}
    for line in tree.splitlines():
        meta,path = line.split("\t",1)
        blobs[path] = meta.split()[2]
    paths = raw.groupby(["model","step"]).source_path.apply(lambda x: sorted(set(x))).to_dict()
    provenance = [paths[(m,s)] for m,s in zip(wide.model,wide.step)]
    wide.insert(0,"source_blob",[";".join(blobs[p] for p in ps) for ps in provenance])
    wide.insert(0,"source_path",[";".join(ps) for ps in provenance])
    wide.insert(0,"source_sha",sha)
    wide["shots"] = 0
    wide = wide[["source_sha","source_path","source_blob","model","step","shots",*METRICS.values()]]
    if any("," in v or '"' in v for col in ["source_path","source_blob"] for v in wide[col]):
        raise ValueError("Unsupported quoting in provenance")
    wide.to_csv(args.output,index=False)
    print(f"Prepared {len(wide)} complete source checkpoints from {sha}")

if __name__ == "__main__":
    main()
