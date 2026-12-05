"""Full pinned git-tree metadata audit. Never extract metric values."""
import collections, gzip, hashlib, json, re, subprocess, sys
from pathlib import Path
REV="0ed1e408923479f8bb89333a21f8638a3077a7ea"
PAT=re.compile(r"^(pythia-(?:14|31|70|160|410)m-seed[0-9])/step([0-9]+)/.+/results_[^/]+\.json$")
def main(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def git(*a): return subprocess.check_output(["git","-C",str(root),*a])
    assert git("rev-parse","HEAD").decode().strip()==REV
    counts=collections.Counter();groups=collections.defaultdict(list);bad=[];taskfiles=collections.Counter()
    with (out/"inventory.jsonl.gz").open("wb") as f, gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        for line in git("ls-tree","-rz","HEAD").split(b"\0"):
            if not line: continue
            meta,path=line.decode().split("\t",1)
            mode,typ,sha=meta.split()
            m=PAT.fullmatch(path)
            if not m: continue
            assert typ=="blob" and mode=="100644",(path,meta)
            raw=(root/path).read_bytes()
            assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha,path
            obj=json.loads(raw)
            run,step=m[1],int(m[2])
            expected="EleutherAI/"+run.removesuffix("-seed0")
            args=obj.get("config",{}).get("model_args") or ""
            fields=dict(re.findall(r"(?:^|,)([^=,]+)=([^,]+)",args))
            valid=fields.get("pretrained")==expected and fields.get("revision")=="step"+str(step) and obj.get("model_name")==expected
            counts["files"]+=1;counts["valid_identity"]+=valid
            if not valid: bad.append({"path":path,"args":args,"model_name":obj.get("model_name")})
            tasks={}
            for t,v in obj["results"].items():
                if not isinstance(v,dict): continue
                n=obj.get("n-samples",{}).get(t,{})
                cfg=obj.get("configs",{}).get(t,{})
                # Only metadata and metric keys, never result values.
                tasks[t]={"metrics":sorted(v),"samples":{k:n[k] for k in ("original","effective") if k in n},"fewshot":obj.get("n-shot",{}).get(t),"version":obj.get("versions",{}).get(t),"dataset_path":cfg.get("dataset_path"),"dataset_name":cfg.get("dataset_name"),"test_split":cfg.get("test_split"),"validation_split":cfg.get("validation_split"),"config_sha256":hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()}
                groups[run,step,t].append(valid);taskfiles[t]+=1
            record={"run":run,"step":step,"path":path,"git_blob":sha,"valid_identity":valid,"model_args":args,"model_name":obj.get("model_name"),"limit":obj.get("config",{}).get("limit"),"tasks":tasks}
            z.write((json.dumps(record,sort_keys=True,separators=(",",":"))+"\n").encode())
    g=collections.defaultdict(collections.Counter)
    for (_,_,t),v in groups.items():
        g[t]["groups"]+=1;g[t]["no_valid_file"]+=not any(v);g[t]["multiple_valid_files"]+=sum(v)>1
    assert counts["files"]==19921,counts
    payload={"revision":REV,"counts":dict(counts),"task_groups":dict(g),"mismatches":bad,"inventory_sha256":hashlib.sha256((out/"inventory.jsonl.gz").read_bytes()).hexdigest()}
    (out/"summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"counts":dict(counts),"tasks":len(g),"inventory_sha256":payload["inventory_sha256"]}))
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
