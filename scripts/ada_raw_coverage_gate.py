"""Metadata-only coverage gate; no scored response or benchmark outcomes downloaded."""
import hashlib, json, sys, urllib.request, urllib.parse
from pathlib import Path

REV = "60221d1033262a41896415e41fff07b5205490c5"
BASE = "https://huggingface.co/api/datasets/hendrydong/reinforce-ada-raw-eval/tree/"+REV+"/"
CAP = 2*1024*1024

def tree(directory):
    url = BASE+directory+"?recursive=true&expand=false"
    out, seen = {}, set()
    for _ in range(10):
        assert url not in seen and url.startswith(BASE+directory+"?")
        seen.add(url)
        req=urllib.request.Request(url,headers={"Accept-Encoding":"identity","User-Agent":"intelligence-horizon-coverage/1"})
        with urllib.request.urlopen(req,timeout=25) as f:
            raw=f.read(CAP+1); links=f.headers.get("Link","")
        assert len(raw)<=CAP
        data=json.loads(raw); assert isinstance(data,list)
        for e in data:
            if e["type"]!="file": continue
            p=e["path"]; assert p.startswith(directory+"/") and p not in out
            l=e.get("lfs") or {}
            out[p]=dict(bytes=e["size"],git_oid=e.get("oid"),lfs_sha256=l.get("oid") or l.get("sha256"))
        next_links=[v.split(">",1)[0].strip()[1:] for v in links.split(",") if 'rel="next"' in v]
        assert len(next_links)<=1
        if not next_links: return out
        url=urllib.parse.urljoin(url,next_links[0])
    raise RuntimeError("Pagination cap exceeded")

def main():
    manifest=Path("results/reinforce_ada_frozen_manifest.json").read_bytes()
    rows=json.loads(manifest)["scenarios"]["reduced"]["manifest"]
    assert sum(r["split"]=="train" for r in rows)==12 and sum(r["split"]=="test" for r in rows)==16
    need={}
    for r in rows:
        assert r["destination"]==r["origin"]+100 and len(r["past"])==5 and max(r["past"])==r["origin"]
        assert (r["destination"]<=525 if r["split"]=="train" else r["origin"]>525)
        for benchmark,steps in (("minerva_math",r["past"]),("olympiadbench",r["past"]+[r["destination"]])):
            directory=r["run"]+"/"+benchmark
            for step in steps:
                path=directory+f"/global_step_{step}/merged_data_score.jsonl"
                prior=need.setdefault(path,r["split"]); assert prior==r["split"]
    trees={d:tree(d) for d in sorted({p.rsplit("/",2)[0] for p in need})}
    entries=[]
    for p,s in sorted(need.items()):
        meta=trees[p.rsplit("/",2)[0]].get(p)
        entries.append(dict(path=p,split=s,metadata=meta))
    missing=[e["path"] for e in entries if e["metadata"] is None]
    invalid=[e["path"] for e in entries if e["metadata"] is not None and
             (not e["metadata"]["lfs_sha256"] or len(e["metadata"]["lfs_sha256"])!=64 or e["metadata"]["bytes"]<=0)]
    summary={s:dict(files=sum(e["split"]==s for e in entries),
                    known_bytes=sum(e["metadata"]["bytes"] for e in entries if e["split"]==s and e["metadata"] is not None)) for s in ("train","test")}
    report=dict(revision=REV,source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),summary=summary,files=entries,
                missing=missing,invalid=invalid,coverage_gate_passed=not (missing or invalid),
                warning="Metadata only. LFS hashes are publisher claims, not locally verified bytes. No outcomes acquired; provenance mismatch unresolved.")
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    if missing or invalid: raise RuntimeError("Frozen coverage gate failed; inspect artifact; do not replace missing origins.")

if __name__=="__main__": main()
