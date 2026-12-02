"""Anonymous score-blind inventory of official Olmo 3 RL run IDs."""
import json,sys,urllib.request
from pathlib import Path
RUNS=[
 ("buq6ny46","Olmo-3-7B-Think"),
 ("29h723j6","Olmo-3-32B-Think"),
 ("w0ql4f5r","Olmo-3-7B-RL-Zero"),
 ("p0l9m3ri","Olmo-3-7B-Instruct"),
 ("9gzo45lx","Olmo-3-32B-Instruct"),
]
QUERY="""query RunKeys($project: String!, $name: String!) {
 project(name: $project, entityName: "ai2-llm") {
 run(name: $name) { name displayName state historyLineCount historyKeys }
 }
}"""
def probe(project,run):
    out=dict(project=project,run=run)
    try:
        body=json.dumps(dict(query=QUERY,variables=dict(project=project,name=run))).encode()
        req=urllib.request.Request("https://api.wandb.ai/graphql",data=body,headers={"Content-Type":"application/json","User-Agent":"intelligence-horizon-rl-metadata/1.0"})
        with urllib.request.urlopen(req,timeout=20) as r:
            obj=json.load(r)
        if obj.get("errors"): raise ValueError(str(obj["errors"])[:500])
        row=obj["data"]["project"]["run"]
        if not row: raise ValueError("null run")
        assert row["name"]==run
        history=row.get("historyKeys") or {}
        if isinstance(history,str): history=json.loads(history)
        keys=history.get("keys",{})
        if not isinstance(keys,(dict,list)): raise ValueError("unrecognized history keys")
        if not all(isinstance(k,str) for k in keys): raise ValueError("nonstring keys")
        out.update(status="accessible",display_name=row.get("displayName"),state=row.get("state"),history_lines=row.get("historyLineCount"),last_step=history.get("lastStep"),keys=sorted(keys))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,AssertionError) as exc:
        out.update(status="access_or_schema_error",error=str(exc)[:500])
    return out
if __name__=="__main__":
    rows=[probe(project,run) for run,public in RUNS for project in ("open_instruct_internal",public)]
    Path(sys.argv[1]).write_text(json.dumps(dict(source="https://github.com/allenai/open-instruct/blob/main/scripts/train/olmo3/README.md",scope="history metadata only; no score values requested",runs=rows),sort_keys=True,indent=2)+"\n")
    for r in rows:
        print(json.dumps({**r,"keys":[k for k in r.get("keys",[]) if any(s in k.lower() for s in ("math","aime","gsm","loss","token","step","omega","eval"))][:120]},sort_keys=True))
