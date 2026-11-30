"""Collect existing Pythia benchmark results without GPU inference."""
import json, csv, urllib.request, re, sys
ROOT = "https://api.github.com/repos/EleutherAI/pythia"
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"intelligence-horizon"}), timeout=60) as r:
        return json.load(r)
def main():
    sha = get(ROOT+"/commits/main")["sha"]
    tree = get(ROOT+"/git/trees/"+sha+"?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("Incomplete source tree")
    paths = [x["path"] for x in tree["tree"] if x["path"].startswith("evals/pythia-v1/") and x["path"].endswith(".json")]
    if not paths:
        raise RuntimeError("No evaluation JSON files found")
    count = 0
    with open(sys.argv[1] if len(sys.argv)>1 else "pythia_metrics.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["source_sha","source_path","model","step","task","metric","value"])
        for path in paths:
            step=re.search(r"step[_-]?(\d+)",path)
            if not step:
                continue
            obj=get("https://raw.githubusercontent.com/EleutherAI/pythia/"+sha+"/"+path)
            for task, metrics in obj.get("results",{}).items():
                if isinstance(metrics,dict):
                    for metric,value in metrics.items():
                        if isinstance(value,(int,float)) and not isinstance(value,bool):
                            w.writerow([sha,path,path.split("/")[2],int(step.group(1)),task,metric,value])
                            count+=1
    if not count:
        raise RuntimeError("No numeric metrics extracted; inspect upstream schema")
    print(f"Collected {count} metric observations from {sha}")
if __name__=="__main__":
    main()
