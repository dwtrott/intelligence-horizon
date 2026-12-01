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
      edges { node { name displayName summaryMetrics } cursor }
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
                out["runs"].append({"id": row["name"], "name": row.get("displayName"), "summary_metric_keys": sorted(metrics)})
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
    result = {"source": ENDPOINT, "scope": "project metadata only; summary keys do not establish temporal data availability", "projects": [inventory(*p) for p in PROJECTS]}
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "olmo_public_inventory.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    for p in result["projects"]:
        print(p["project"], p["status"], len(p["runs"]), p.get("error", ""))
