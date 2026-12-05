"""List pinned archive; sample only metadata, never metric values. Standard CPU."""
import collections, hashlib, json, re, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile
REPO="EleutherAI/polypythias-evals"
REV="0ed1e408923479f8bb89333a21f8638a3077a7ea"
PAT=re.compile(r"^(pythia-(?:14|31|70|160|410)m-seed[0-9])/step([0-9]+)/.+/results_[^/]+\.json$")
def main(out):
    api=HfApi()
    groups=collections.defaultdict(lambda: collections.defaultdict(list))
    ignored=[]
    for f in api.list_repo_tree(REPO,repo_type="dataset",revision=REV,recursive=True):
        if not isinstance(f,RepoFile): continue
        m=PAT.fullmatch(f.path)
        if not m:
            ignored.append(f.path)
            continue
        groups[m[1]][int(m[2])].append(f)
    expected={f"pythia-{s}m-seed{k}" for s in (14,31,70,160,410) for k in range(10)}
    if not groups: raise RuntimeError("empty inventory; check path convention")
    records=[]
    listing={}
    def scalar(x):
        return x if isinstance(x,(str,int,float,bool)) or x is None else None
    for run,steps in sorted(groups.items()):
        keys=sorted(steps)
        listing[run]={str(t):[{"path":f.path,"size":f.size,"blob_id":f.blob_id} for f in sorted(steps[t],key=lambda f:f.path)] for t in keys}
        for step in sorted({keys[0],keys[(len(keys)-1)//2],keys[-1]}):
            for f in sorted(steps[step],key=lambda f:f.path):
                p=hf_hub_download(REPO,f.path,repo_type="dataset",revision=REV)
                raw=Path(p).read_bytes()
                sha=hashlib.sha256(raw).hexdigest()
                if f.lfs is None:
                    gitsha=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
                    assert gitsha==f.blob_id,(f.path,gitsha,f.blob_id)
                else:
                    assert sha==f.lfs.sha256
                obj=json.loads(raw)
                results=obj.get("results",{})
                if not isinstance(results,dict): raise ValueError(f.path)
                # Metric keys only; numeric scores are neither extracted nor printed.
                tasks={str(k):sorted(map(str,v.keys())) if isinstance(v,dict) else [] for k,v in results.items()}
                conf=obj.get("config",{})
                metadata={k:scalar(conf.get(k)) for k in ("model","model_args","batch_size","limit","num_fewshot")} if isinstance(conf,dict) else {}
                model={k:scalar(obj.get(k)) for k in ("model_name","model_name_sanitized","model_revision","model_dtype","model_num_parameters")}
                n=obj.get("n-samples",{})
                counts={k:{a:v[a] for a in ("original","effective") if a in v and isinstance(v[a],int)} for k,v in n.items() if isinstance(v,dict)} if isinstance(n,dict) else {}
                records.append({"run":run,"step":step,"path":f.path,"sha256":sha,"tasks":tasks,"counts":counts,"model":model,"config":metadata})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    payload={"revision":REV,"missing_expected_runs":sorted(expected-set(groups)),"unexpected_runs":sorted(set(groups)-expected),"ignored_paths":sorted(ignored),"listing":listing,"sample":records}
    (out/"metadata.json").write_text(json.dumps(payload,sort_keys=True,separators=(",",":"))+"\n")
    # Only availability counts, no score values.
    task_counts=collections.Counter(t for r in records for t in r["tasks"])
    summary={"runs":len(groups),"checkpoint_groups":sum(len(v) for v in groups.values()),"result_files":sum(len(f) for v in groups.values() for f in v.values()),"sample_files":len(records),"missing_expected_runs":payload["missing_expected_runs"],"unexpected_runs":payload["unexpected_runs"],"task_file_counts":dict(sorted(task_counts.items())),"metadata_sha256":hashlib.sha256((out/"metadata.json").read_bytes()).hexdigest()}
    (out/"summary.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,sort_keys=True))
if __name__=="__main__": main(sys.argv[1])
