"""Normalize the official Pythia v1 benchmark files from a local Git checkout."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess

def collect(root):
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    base = root / "evals" / "pythia-v1"
    files = sorted(base.rglob("*.json"))
    if not files:
        raise ValueError(f"No JSON files under {base}")
    rows = {}
    ignored = []
    for path in files:
        rel = path.relative_to(base)
        model = rel.parts[0]
        step = re.search(r"step[_-]?(\d+)", str(rel), re.I)
        shot = re.search(r"(?<!\d)([05])[-_]?shot", str(rel), re.I)
        if not shot:
            word = re.search(r"(zero|five)[-_]shot", str(rel), re.I)
            shots = {"zero": 0, "five": 5}[word[1].lower()] if word else None
        else:
            shots = int(shot[1])
        if not step or shots is None:
            ignored.append(str(rel))
            continue
        obj = json.loads(path.read_text())
        for task, metrics in obj.get("results", {}).items():
            if not isinstance(metrics, dict):
                continue
            for metric, value in metrics.items():
                if type(value) not in (int, float) or not math.isfinite(value):
                    continue
                key = (model, int(step[1]), shots, task, metric)
                if key in rows and rows[key][-1] != value:
                    raise ValueError(f"Conflicting duplicate observation {key}")
                rows[key] = (sha, str(path.relative_to(root)), *key, value)
    print(f"Source {sha}: {len(files)} files, {len(ignored)} unparsed paths, {len(rows)} metric observations")
    if ignored:
        print("Example skipped paths:", ignored[:10])
    if not rows:
        raise ValueError("No metrics extracted")
    return rows.values()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_sha", "source_path", "model", "step", "shots", "task", "metric", "value"])
        writer.writerows(collect(args.root))

if __name__ == "__main__":
    main()
