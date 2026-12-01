"""Anonymous public W&B project probe; inventory keys only, no outcome inspection.
No credentials or model inference. JSON error status is retained, never treated as empty data.
"""
import json
import pathlib
import urllib.request
import urllib.error
import sys
PROJECTS = [
    ("ai2-llm", "Olmo-3-1025-7B"),
    ("ai2-llm", "Olmo-3-1125-32B"),
]
ENDPOINT = "https://api.wandb.ai/graphql"
QUERY = """query ProjectRuns($entity: String!, $project: String!, $after: String) {
  project(name: $project, entityName: $entity) {
    runs(first: 50, after: $after) {
      edges { node { name displayName state group jobType historyLineCount historyKeys summaryMetrics } cursor }
      pageInfo { hasNextPage endCursor }
    }
  }
}"""
def fetch(entity, project, after):
    body = json.dumps({"query": QUERY, "variables": dict(entity=entity, project=project, after=after)}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json", "User-Agent": "intelligence-horizon-public-inventory/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        obj = json.load(resp)
    if obj.get("errors"):
        raise ValueError(str(obj["errors"]))
    return obj["data"]["project"]["runs"]

def inventory(entity, project):
    out = {"entity": entity, "project": project, "runs": [], "complete": False}
    try:
        cursor = None
        for _ in range(10):  # bounded inventory; no automatic large download
            page = fetch(entity, project, cursor)
            for edge in page["edges"]:
                row = edge["node"]
                metrics = row.get("summaryMetrics") or {}
                if isinstance(metrics, str):
                    metrics = json.loads(metrics)
                history = row.get("historyKeys") or {}
                if isinstance(history, str):
                    history = json.loads(history)
                # Keep names and count/step metadata, never metric values.
                keys = history.get("keys", {}) if isinstance(history, dict) else {}
                if isinstance(keys, dict):
                    names = sorted(keys)
                elif isinstance(keys, list) and all(isinstance(k, str) for k in keys):
                    names = sorted(set(keys))
                else:
                    names = []
                out["runs"].append({
                    "id": row["name"], "name": row.get("displayName"),
                    "state": row.get("state"), "group": row.get("group"),
                    "job_type": row.get("jobType"), "history_line_count": row.get("historyLineCount"),
                    "history_last_step": history.get("lastStep") if isinstance(history, dict) else None,
                    "history_keys": names,
                    "history_schema_fields": sorted(history) if isinstance(history, dict) else [],
                    "summary_metric_keys": sorted(metrics)
                })
            info = page["pageInfo"]
            if not info["hasNextPage"]:
                out["complete"] = True
                break
            new_cursor = info["endCursor"]
            if not new_cursor or new_cursor == cursor:
                raise ValueError("pagination cursor missing or repeated")
            cursor = new_cursor
        out["status"] = "accessible" if out["complete"] else "page_limit"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        out["status"] = "access_or_schema_error"
        out["error"] = str(exc)[:500]
    return out

if __name__ == "__main__":
    result = {"source": ENDPOINT, "scope": "project metadata and logged history key names only; no outcome values inspected", "projects": [inventory(*p) for p in PROJECTS]}
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "olmo_public_inventory.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    for p in result["projects"]:
        print(p["project"], p["status"], len(p["runs"]), p.get("error", ""))
        for r in p["runs"]:
            keys = r["history_keys"]
            candidates = [k for k in keys if any(t in k.lower() for t in ("gsm", "math", "aime", "arc", "hellaswag", "loss", "token", "flop", "step")) and not k.startswith("system/")]
            if candidates:
                print(json.dumps({"id": r["id"], "name": r["name"], "group": r["group"], "lines": r["history_line_count"], "last": r["history_last_step"], "candidate_keys": candidates[:100]}, sort_keys=True))
