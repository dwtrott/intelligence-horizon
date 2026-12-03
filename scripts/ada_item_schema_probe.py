"""Bounded schema-only probe of one training-side Reinforce-Ada checkpoint."""
import collections, hashlib, json, urllib.request, sys
REV="60221d1033262a41896415e41fff07b5205490c5"
BASE="https://huggingface.co/datasets/hendrydong/reinforce-ada-raw-eval/resolve/"+REV+"/grpo_n8/minerva_math/global_step_250/"
CAP=2*1024*1024
def schema(v,depth=0):
    if depth>=4: return type(v).__name__
    if isinstance(v,dict): return {k:schema(x,depth+1) for k,x in sorted(v.items())}
    if isinstance(v,list): return {"type":"list","length":len(v),"first":schema(v[0],depth+1) if v else None}
    return type(v).__name__
def main():
    out={"revision":REV,"checkpoint":"grpo_n8/minerva_math/global_step_250","cap_bytes":CAP,"files":{}}
    for name in ("merged_data_score.jsonl","merged_data.jsonl"):
        req=urllib.request.Request(BASE+name,headers={"Range":f"bytes=0-{CAP-1}","Accept-Encoding":"identity","User-Agent":"intelligence-horizon-schema-audit/1"})
        with urllib.request.urlopen(req,timeout=45) as response:
            status=response.status; headers={k:response.headers.get(k) for k in ("Content-Range","Content-Length","ETag")}
            raw=response.read(CAP)
        # Discard the potentially partial final line, never emit prompt or response content.
        rows=[json.loads(line) for line in raw.split(b"\n")[:-1] if line.strip()]
        shapes=collections.Counter(json.dumps(schema(row),sort_keys=True) for row in rows)
        out["files"][name]={"http_status":status,"headers":headers,"bytes_read":len(raw),"prefix_sha256":hashlib.sha256(raw).hexdigest(),"complete_rows":len(rows),"schemas":[{"count":n,"schema":json.loads(s)} for s,n in sorted(shapes.items())]}
        if not rows: raise RuntimeError("No complete rows inside byte cap: do not increase without review")
    with open(sys.argv[1],"w") as f: json.dump(out,f,indent=2,sort_keys=True)
if __name__=="__main__": main()
