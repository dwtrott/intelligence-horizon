"""Public, score-blind coverage audit of explicitly selected Olmo stage-1 histories.
The sampledHistory endpoint is NOT an exhaustive scan. No model fitting here.
"""
import hashlib
import json
import math
import pathlib
import sys
import urllib.request

RUNS = [
    ("Olmo-3-1025-7B", "ej79z38y", "7B late long segment"),
    ("Olmo-3-1125-32B", "9o6ojvac", "32B middle long segment"),
    ("Olmo-3-1125-32B", "0ttgnsmq", "32B final segment"),
]
METRICS = {
    "target": "eval/downstream/arc_challenge_test_mc_5shot_fast (accuracy v2)",
    "arithmetic": "eval/downstream/basic_skills_arithmetic_rc_5shot (log soft loss v2)",
    "validation_ce": "eval/lm/c4_en-validation/CE loss",
    "gold_math_bpb": "eval/downstream/minerva_math_500_gold_bpb_0shot (BPB v2)",
    "tokens": "throughput/total tokens",
}
QUERY = """query RunSampledHistory($project: String!, $entity: String!, $name: String!, $specs: [JSONString!]!) {
  project(name: $project, entityName: $entity) {
    run(name: $name) { sampledHistory(specs: $specs) }
  }
}"""
def fetch(project, run, metric, budget):
    spec = json.dumps(dict(keys=["_step", metric], samples=budget))
    body = json.dumps(dict(query=QUERY, variables=dict(project=project, entity="ai2-llm", name=run, specs=[spec]))).encode()
    req = urllib.request.Request("https://api.wandb.ai/graphql", data=body, headers={"Content-Type": "application/json", "User-Agent": "intelligence-horizon-coverage/1.0"})
    with urllib.request.urlopen(req, timeout=45) as response:
        obj = json.load(response)
    if obj.get("errors"):
        raise ValueError(str(obj["errors"])[:400])
    rows = obj["data"]["project"]["run"]["sampledHistory"][0]
    if isinstance(rows, str):
        rows = json.loads(rows)
    points = {}
    for row in rows:
        step, value = row.get("_step"), row.get(metric)
        if type(step) not in (int, float) or not math.isfinite(step) or int(step) != step or type(value) not in (int, float) or not math.isfinite(value):
            continue
        step = int(step)
        if step in points and points[step] != value:
            raise ValueError("conflicting duplicate step")
        points[step] = value
    return points

def main():
    out = {"scope": "sampled coverage only; no score values persisted or printed", "selection": RUNS, "metrics": METRICS, "sample_budgets": [500, 2000], "runs": []}
    for project, run, description in RUNS:
        entry = dict(project=project, run=run, description=description, metrics={})
        coverage = {}
        for name, key in METRICS.items():
            budgets = (500, 2000) if name != "tokens" else (2000,)
            sets = {}
            meta = {}
            for budget in budgets:
                try:
                    points = fetch(project, run, key, budget)
                    steps = set(points)
                    sets[budget] = steps
                    meta[str(budget)] = dict(count=len(steps), first=min(steps, default=None), last=max(steps, default=None), step_sha256=hashlib.sha256(json.dumps(sorted(steps)).encode()).hexdigest(), at_or_above_budget=len(steps)>=budget)
                except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                    meta[str(budget)] = dict(error=str(exc)[:400])
            if 500 in sets and 2000 in sets:
                meta["same_step_set"] = sets[500] == sets[2000]
            if 2000 in sets:
                coverage[name] = sets[2000]
            entry["metrics"][name] = meta
        required = ("target", "arithmetic", "validation_ce")
        if all(k in coverage for k in required):
            common = set.intersection(*(coverage[k] for k in required))
            entry["exact_common_eval_steps"] = sorted(common)
            entry["exact_common_eval_token_steps"] = sorted(common & coverage.get("tokens", set())) if "tokens" in coverage else None
        else:
            entry["exact_common_eval_steps"] = None
        out["runs"].append(entry)
        print(json.dumps(dict(run=run, project=project, metrics=entry["metrics"], common_count=None if entry["exact_common_eval_steps"] is None else len(entry["exact_common_eval_steps"]), token_common_count=None if entry.get("exact_common_eval_token_steps") is None else len(entry["exact_common_eval_token_steps"])), sort_keys=True), flush=True)
    pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=2)+"\n")
    if not any(r["exact_common_eval_steps"] for r in out["runs"]):
        raise SystemExit("No common observed evaluation steps; see coverage artifact")

if __name__ == "__main__":
    main()
