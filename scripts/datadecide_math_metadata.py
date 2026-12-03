"""Score-blind metadata-only acquisition; no metrics column is read.
Run at repository root: python scripts/datadecide_math_metadata.py output.json
Requires pyarrow==18.1.0; hashes inherited from prior verified inventory.
"""
import collections
import hashlib
import json
import math
import pathlib
import sys
import tempfile
import urllib.request
import pyarrow.parquet as pq
from datadecide_backtest import SHAS, BASE, REV

TASKS = ("mmlu_college_mathematics", "mmlu_elementary_mathematics",
         "mmlu_high_school_mathematics", "mmlu_formal_logic")
COLS = ["params", "data", "task", "step", "seed", "chinchilla", "tokens", "compute"]

def main():
    gate = json.loads(pathlib.Path("results/datadecide_exact_checkpoint_gate.json").read_text())
    support = json.loads(pathlib.Path("results/datadecide_mathematical_horizon_support.json").read_text())
    by_key = {tuple(json.loads(r["key"])):r for r in gate["details"]}
    wanted = {(key, s) for key, r in by_key.items() for s in r["matchedSteps"]}
    rows, conflicts, seen = {}, set(), set()
    counts = collections.Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for i, expected in enumerate(SHAS):
            name = f"train-{i:05d}-of-00004.parquet"
            p = pathlib.Path(tmp) / name
            h = hashlib.sha256()
            with urllib.request.urlopen(BASE+name, timeout=120) as response, p.open("wb") as out:
                while block := response.read(1024*1024):
                    out.write(block)
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError("hash mismatch: "+name)
            for batch in pq.ParquetFile(p).iter_batches(batch_size=16384, columns=COLS):
                assert batch.schema.names == COLS
                for r in batch.to_pylist():
                    counts["all_metadata_rows"] += 1
                    if r["task"] not in TASKS:
                        continue
                    counts["mathematical_task_rows"] += 1
                    key = (r["data"],r["params"],r["seed"],r["chinchilla"])
                    step = r["step"]
                    if (key,step) not in wanted:
                        continue
                    k = (key,step,r["task"])
                    if k in seen:
                        conflicts.add((key,step))
                        counts["duplicate_task_keys"] += 1
                    seen.add(k)
                    tokens = support["batch"][key[1]]*support["seq"]*step
                    compute = 6*support["params"][key[1]]*tokens
                    if r["tokens"] != tokens or not math.isclose(r["compute"],compute,rel_tol=1e-12,abs_tol=0):
                        conflicts.add((key,step))
                        counts["coordinate_mismatch"] += 1
                    rows.setdefault((key,step),set()).add(r["task"])
            p.unlink()
    complete = {k for k,v in rows.items() if v==set(TASKS) and k not in conflicts}
    by_size, by_corpus, details = {}, {}, []
    counts["candidate_checkpoint_keys"]=len(wanted)
    counts["complete_checkpoint_keys"]=len(complete)
    counts["missing_or_incomplete"]=len(wanted-complete)
    counts["conflicting_checkpoint_keys"]=len(conflicts)
    for d in support["details"]:
        key = tuple(json.loads(d["key"]))
        # Rebuild the same causal design from the actual complete task panel;
        # also report frozen coordinate-pair survival for comparison.
        s = [s for s in by_key[key]["matchedSteps"] if (key,s) in complete]
        factor = support["batch"][key[1]]*support["seq"]/support["params"][key[1]]
        pairs=[]
        for i in range(4,len(s)):
            j=next((j for j in range(i+1,len(s)) if (s[j]-s[i])*factor>=10),None)
            if j is None or (s[j]-s[i])*factor>12:
                continue
            role="early" if s[j]*factor<=50 else "late" if s[i]*factor>=50 else "gap"
            pairs.append({"origin":s[i],"destination":s[j],"history":s[i-4:i+1],
                          "horizon":(s[j]-s[i])*factor,"role":role})
        survived=sum(all((key,t) in complete for t in p["history"]+[p["destination"]]) for p in d["pairs"])
        early=sum(p["role"]=="early" for p in pairs)
        late=sum(p["role"]=="late" for p in pairs)
        for obj,k in [(by_size,key[1]),(by_corpus,key[0])]:
            z=obj.setdefault(k,collections.Counter())
            z.update({"runs":1,"complete":len(s),"earlyRuns":int(early>0),"lateRuns":int(late>0),
                      "earlyOrigins":early,"lateOrigins":late,"frozenPairSurvival":survived})
        details.append({"key":list(key),"steps":s,"pairs":pairs,"frozenPairSurvival":survived})
    result={"revision":REV,"hashes":SHAS,"metadataColumns":COLS,"tasks":TASKS,
            "counts":dict(counts),"bySize":by_size,"byCorpus":by_corpus,"details":details}
    pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="details"},indent=2))
if __name__=="__main__":
    main()
