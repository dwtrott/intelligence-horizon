"""Training-side scored response acquisition. No held-out downloads."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REV = "60221d1033262a41896415e41fff07b5205490c5"
BASE = "https://huggingface.co/datasets/hendrydong/reinforce-ada-raw-eval/resolve/" + REV + "/"
COVERAGE_SHA = "f630495c07deeb22c69093250861bb9692514901103aa7450fbb20a66c21d2f3"
RUNS = ("grpo_n8", "grpo_n16", "reinforce_ada_n8")

def parse(stream, size, sha):
    digest = hashlib.sha256()
    total = 0
    items = {}
    for line in stream:
        total += len(line)
        if total > size:
            raise ValueError("File exceeds frozen size")
        digest.update(line)
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row["problem"], str) or not isinstance(row["gt"], str):
            raise ValueError("Invalid identity schema")
        key = hashlib.sha256(json.dumps([row["problem"], row["gt"]], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        scores = row["scores"]
        if len(scores) != 64 or len(row["responses"]) != 64 or not all(isinstance(s, (int, float)) and s in (0, 1) for s in scores):
            raise ValueError("Invalid score schema")
        if key in items:
            raise ValueError("Duplicate item")
        items[key] = int(sum(scores))
    if total != size or digest.hexdigest() != sha or not items:
        raise ValueError("File integrity or empty panel failure")
    return items

def select(raw, run):
    if hashlib.sha256(raw).hexdigest() != COVERAGE_SHA or run not in RUNS:
        raise ValueError("Unexpected frozen manifest or run")
    manifest = json.loads(raw)
    if manifest["revision"] != REV or not manifest["coverage_gate_passed"]:
        raise ValueError("Coverage gate failed")
    entries = [e for e in manifest["files"] if e["split"] == "train" and e["path"].split("/")[0] == run]
    expected = {f"{run}/{task}/global_step_{t}/merged_data_score.jsonl"
                for task, end in (("minerva_math", 400), ("olympiadbench", 500))
                for t in range(50, end+1, 50)}
    if len(entries) != 18 or {e["path"] for e in entries} != expected:
        raise ValueError("Training paths differ from frozen protocol")
    if sum(e["metadata"]["bytes"] for e in entries) > 1_600_000_000:
        raise ValueError("Per-job byte cap exceeded")
    return entries

def main():
    coverage, run, output = sys.argv[1:]
    entries = select(Path(coverage).read_bytes(), run)
    result = {}
    panels = {}
    for entry in entries:
        path = entry["path"]
        task = path.split("/")[1]
        meta = entry["metadata"]
        req = urllib.request.Request(BASE + path, headers={"Accept-Encoding": "identity", "User-Agent": "intelligence-horizon-training/1"})
        with urllib.request.urlopen(req, timeout=60) as stream:
            if stream.status != 200:
                raise ValueError("Download did not return full file")
            items = parse(stream, meta["bytes"], meta["lfs_sha256"])
        if task in panels and items.keys() != panels[task]:
            raise ValueError("Item panel mismatch: " + path)
        panels[task] = items.keys()
        result[path] = {"metadata": meta, "n": 64, "counts": items}
        print("Verified", path, len(items), flush=True)
    report = {"revision": REV, "coverage_sha256": COVERAGE_SHA, "split": "train", "run": run,
              "files": result, "warning": "Raw-score-defined proxy only; grading equivalence and independence unverified."}
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")

if __name__ == "__main__":
    main()
