"""CPU-only independent dataset inventory; no model weights or fitting.
Usage: python scripts/inventory_datadecide.py [output.json]
Requires pyarrow==18.1.0. Downloads only the four raw task-level shards.
"""
import ast
import collections
import hashlib
import json
import pathlib
import sys
import tempfile
import urllib.request
import pyarrow.parquet as pq

REV = "9919b5a0e61e57a85021263918fa82d6ceaee038"
BASE = "https://huggingface.co/datasets/allenai/DataDecide-eval-results/resolve/" + REV + "/data/"
COLS = ["params", "data", "task", "step", "seed", "chinchilla", "tokens", "compute", "metrics"]

def main():
    tasks = collections.Counter()
    keys = collections.defaultdict(collections.Counter)
    groups = collections.Counter()
    metric_errors = 0
    sources = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(4):
            name = f"train-{i:05d}-of-00004.parquet"
            path = pathlib.Path(tmp) / name
            with urllib.request.urlopen(BASE + name, timeout=120) as r, path.open("wb") as out:
                h = hashlib.sha256()
                while block := r.read(1024*1024):
                    out.write(block)
                    h.update(block)
            p = pq.ParquetFile(path)
            sources.append({"path":name,"sha256":h.hexdigest(),"rows":p.metadata.num_rows})
            for batch in p.iter_batches(batch_size=16384, columns=COLS):
                for r in batch.to_pylist():
                    task = r["task"]
                    tasks[task] += 1
                    groups[(r["data"],r["params"],r["seed"],r["chinchilla"])] += 1
                    try:
                        m = r["metrics"]
                        if isinstance(m,str):
                            try: m=json.loads(m)
                            except json.JSONDecodeError: m=ast.literal_eval(m)
                        if not isinstance(m,dict): raise ValueError("metrics not dict")
                        keys[task].update(m.keys())
                    except (ValueError, SyntaxError, TypeError):
                        metric_errors += 1
            path.unlink()
    result = {"revision":REV,"sources":sources,"rows":sum(tasks.values()),
              "tasks":dict(sorted(tasks.items())),
              "metric_keys":{k:dict(sorted(v.items())) for k,v in sorted(keys.items())},
              "run_groups":[{"data":k[0],"params":k[1],"seed":k[2],"chinchilla":k[3],"rows":v} for k,v in sorted(groups.items())],
              "unparsed_metrics":metric_errors}
    pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "datadecide_inventory.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"rows":result["rows"],"task_count":len(tasks),"run_groups":len(groups),"unparsed_metrics":metric_errors,"tasks":sorted(tasks)},indent=2))

if __name__ == "__main__":
    main()
