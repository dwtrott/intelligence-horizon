"""Retrospective event inventory, NOT an independent forecast.
Run with Python 3.11+; standard library only, no model inference.
"""
import hashlib
import json
import pathlib
import re
import sys
import urllib.request

REV = "6ef3e31ccda25fa16bf0f5e4d8cb8273edde7d18"
URL = f"https://huggingface.co/IFM/K2-V2-Instruct/resolve/{REV}/README.md"
STAGES = ["base", "mid-1", "mid-2", "mid-3", "mid-4"]
TASKS = {"MATH": "MATH", "AIME 2025": "AIME2025", "GSM8K": "GSM8K"}

def extract(raw):
    rows = {}
    active = False
    for line in raw.splitlines():
        cells = [re.sub(r"</?u>", "", c.strip().replace("**", "")).strip() for c in line.strip().strip("|").split("|")]
        if cells[1:6] == STAGES:
            active = True
            continue
        if active and "Below we report the evaluation results" in line:
            break
        if not active or not cells or cells[0] not in TASKS:
            continue
        name = TASKS[cells[0]]
        if name in rows:
            raise ValueError("Ambiguous task in stage table: " + name)
        scores = [float(c) for c in cells[1:6]]
        if len(scores) != len(STAGES) or not all(0 <= x <= 100 for x in scores):
            raise ValueError("Bad stage scores")
        rows[name] = scores
    if set(rows) != set(TASKS.values()):
        raise ValueError("Missing stage table or task")
    return rows

def events(rows):
    out = []
    for task in TASKS.values():
        scores = rows[task]
        for threshold in (40, 50):
            i = next((i for i in range(1, len(scores))
                      if scores[i-1] >= threshold and scores[i] >= threshold), None)
            initially_above = scores[0] >= threshold
            out.append(dict(task=task, threshold=threshold, initially_above=initially_above,
                            first_confirmation=None if initially_above or i is None else STAGES[i],
                            first_crossing=None if initially_above or i is None else STAGES[i-1]))
    return out

def main():
    raw = urllib.request.urlopen(URL, timeout=45).read()
    rows = extract(raw.decode("utf-8"))
    actual = events(rows)
    expected = json.loads(pathlib.Path("results/k2v2_stage_feasibility.json").read_text())
    assert rows == expected["percent_scores"], "Source table does not match archived transcription"
    assert actual == expected["threshold_events"], "Event inventory mismatch"
    result = {**expected, "source_sha256": hashlib.sha256(raw).hexdigest(), "verified_source": True}
    pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "k2v2_verified.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
