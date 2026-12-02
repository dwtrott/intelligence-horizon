"""Score-blind inventory of One-Shot RLVR and explicit OLMo eval coordinates.
Only metadata and coordinate co-occurrence are retained; no benchmark values.
"""
import json, math, pathlib, sys, urllib.request, re
from concurrent.futures import ThreadPoolExecutor
import probe_olmo_public as probe
from olmo_sampled_coverage import QUERY
probe.QUERY = probe.QUERY.replace(" summaryMetrics", "")
OLMO=("ai2-llm","Olmo-3-7B-RL-Zero")
NEW=("yipingwanguw","verl_few_shot")
RUNS={"kl07u3lf":"rlzero","ydkgbnai":"rlzero","zim8gcyv":"dapo"}
BUDGETS=(500,3000)
def query(run,metric,key,budget):
    keys=list(dict.fromkeys(["_step",metric,key]))
    spec=json.dumps(dict(keys=keys,samples=budget))
    body=json.dumps(dict(query=QUERY,variables=dict(project=OLMO[1],entity=OLMO[0],name=run,specs=[spec]))).encode()
    req=urllib.request.Request(probe.ENDPOINT,data=body,headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon-coordinate-audit/1"})
    with urllib.request.urlopen(req,timeout=30) as f: obj=json.load(f)
    if obj.get("errors"): raise ValueError(str(obj["errors"])[:300])
    rows=obj["data"]["project"]["run"]["sampledHistory"][0]
    if isinstance(rows,str): rows=json.loads(rows)
    seen={}
    for row in rows:
        s,v,k=row.get("_step"),row.get(metric),row.get(key)
        if type(s) not in (int,float) or not math.isfinite(s) or int(s)!=s or type(v) not in (int,float) or not math.isfinite(v): continue
        # Numeric coordinate candidates or explicit checkpoint path/id only.
        if type(k) not in (str,int,float) or isinstance(k,float) and not math.isfinite(k): continue
        if s in seen and seen[s]!=k: raise ValueError("conflicting coordinate")
        seen[int(s)]=k
    return {"pairs":sorted(seen.items()),"returned_rows":len(rows),"at_budget":len(rows)>=budget}
def candidate(k):
    # Exclude throughput, counts, scores, losses and arbitrary metric values.
    return k in ("_timestamp","training_step","global_step","episode","step") or bool(re.search(r"(?:^|[./_])(checkpoint(?:_id|_path|_step)?|model_path|model_name_or_path|eval_step|training_step|global_step|wandb_run_step)(?:$|[./])",k,re.I))
def audit(job):
    run,metric,key=job
    d={"run":run,"metric":metric,"key":key}
    for b in BUDGETS:
        try: d[str(b)]=query(run,metric,key,b)
        except Exception as exc: d[str(b)]={"error":type(exc).__name__+": "+str(exc)[:200]}
    a,c=d["500"],d["3000"]
    d["stable"]=("pairs" in a and "pairs" in c and a["pairs"]==c["pairs"] and not a["at_budget"] and not c["at_budget"])
    return d
def main(path):
    olmo=probe.inventory(*OLMO)
    new=probe.inventory(*NEW)
    jobs=[]
    for r in olmo["runs"]:
        rid=r["id"]
        if rid not in RUNS: continue
        metrics=[f"oe_eval_metrics/aime:zs_cot_r1::pass_at_32_{year}_{RUNS[rid]}.pass_at_1" for year in (2024,2025)]
        if RUNS[rid]=="rlzero": metrics.append("oe_eval_metrics/minerva_math_500::hamish_zs_reasoning_rlzero.exact_match")
        for m in metrics:
            # Always audit timestamp; remaining fields must be observed in schema.
            keys=sorted(set(["_timestamp"]+[k for k in r["history_keys"] if candidate(k) and (not k.startswith("oe_eval_metrics/") or k.rsplit(".",1)[0].startswith(m.rsplit(".",1)[0]))]))
            for k in keys: jobs.append((rid,m,k))
    if len(jobs)>120: raise ValueError("coordinate request cap exceeded")
    with ThreadPoolExecutor(max_workers=4) as pool: audits=list(pool.map(audit,jobs))
    out={"scope":"metadata and sampled co-occurrence only; timestamp is not proof of availability; training-step co-occurrence is not proof of evaluated-checkpoint identity; no scores retained","olmo":olmo,"one_shot":new,"audits":audits}
    pathlib.Path(path).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print("OLMo",olmo["status"],len(olmo["runs"]),"One-shot",new["status"],len(new["runs"]),flush=True)
    for r in new["runs"]:
        print(json.dumps({"id":r["id"],"name":r["name"],"state":r["state"],"keys":[k for k in r["history_keys"] if any(x in k.lower() for x in ("val/","eval/","loss","token","step"))]},sort_keys=True),flush=True)
    for a in audits:
        print(json.dumps({"run":a["run"],"metric":a["metric"],"key":a["key"],"stable":a["stable"],"count":len(a["3000"].get("pairs",[])),"error":a["3000"].get("error")},sort_keys=True),flush=True)
    if olmo["status"]!="accessible" and new["status"]!="accessible": raise RuntimeError("both metadata acquisitions failed")
if __name__=="__main__": main(sys.argv[1])
