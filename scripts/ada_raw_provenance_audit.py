"""Bounded provenance audit, only the already inspected grpo_n8/Minerva pair.
Compare scored and original response identities, not benchmark correctness.
No held-out paths or response text in output.
"""
import hashlib,json,sys,urllib.request
from collections import Counter
from pathlib import Path
from ada_raw_coverage_gate import tree, REV
BASE="https://huggingface.co/datasets/hendrydong/reinforce-ada-raw-eval/resolve/"+REV+"/"
CAP=64*1024*1024
DIR="grpo_n8/minerva_math"
EXPECTED={250:"335759d8abdecb88935eeb4c07073a329d62d1902deb4a16e41099307caca2c1",300:"0d3351432c66b6c14a7a30efaa910f02e8dcad523c2584573c4600744458795a"}
def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest()
def get(path,metadata):
    assert path.startswith(DIR+"/") and path in metadata
    meta=metadata[path]; size=meta["bytes"]
    assert 0<size<=CAP and len(meta["lfs_sha256"] or "")==64
    req=urllib.request.Request(BASE+path,headers={"Accept-Encoding":"identity","User-Agent":"intelligence-horizon-provenance/1"})
    with urllib.request.urlopen(req,timeout=60) as f:
        raw=f.read(size+1)
    h=hashlib.sha256(raw).hexdigest()
    assert len(raw)==size and h==meta["lfs_sha256"]
    return raw,h
def panel(raw):
    data={}; schemas=Counter(); missing=0
    for line in raw.splitlines():
        if not line.strip(): continue
        r=json.loads(line); schemas[tuple(sorted(r))]+=1
        if not all(k in r for k in ("problem","gt","responses")) or not isinstance(r["responses"],list):
            missing+=1; continue
        key=digest([r["problem"],r["gt"]]); assert key not in data
        responses=[digest(x) for x in r["responses"]]
        score=r.get("scores"); valid=isinstance(score,list) and len(score)==len(responses) and all(x in (0,1) for x in score)
        data[key]=(responses,score if valid else None)
    return data,{"schema_counts":[{"fields":list(k),"rows":v} for k,v in sorted(schemas.items())],"unparsed_rows":missing,"parsed_items":len(data),"binary_score_items":sum(s is not None for _,s in data.values())}
def compare(a,b):
    common=a.keys()&b.keys(); ordered=unordered=score_comparable=score_equal=0
    for k in common:
        x,s=a[k]; y,t=b[k]
        ordered+=x==y; unordered+=Counter(x)==Counter(y)
        if x==y and s is not None and t is not None:
            score_comparable+=1; score_equal+=s==t
    return dict(common_items=len(common),identities_equal=a.keys()==b.keys(),ordered_response_matches=ordered,response_multiset_matches=unordered,ordered_score_comparable_items=score_comparable,ordered_score_equal_items=score_equal)
def main():
    out={"revision":REV,"checkpoints":{},"warning":"Response identity does not validate mathematical grading. Original schema differences can leave comparison indeterminate."}
    try:
        meta=tree(DIR)
        for step,expected in EXPECTED.items():
            row={}
            out["checkpoints"][str(step)]=row
            panels=[]
            for name in ("merged_data_score.jsonl","merged_data.jsonl"):
                path=DIR+f"/global_step_{step}/"+name
                raw,h=get(path,meta)
                if name=="merged_data_score.jsonl": assert h==expected
                p,a=panel(raw); row[name]={"bytes":len(raw),"sha256":h,**a}; panels.append(p)
                del raw
            row["comparison"]=compare(*panels)
            assert row["merged_data_score.jsonl"]["parsed_items"]==272
            assert row["merged_data_score.jsonl"]["binary_score_items"]==272
        out["audit_completed"]=True
    except Exception as e:
        out["audit_completed"]=False
        out["error_type"]=type(e).__name__
        raise
    finally:
        Path(sys.argv[1]).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__": main()
