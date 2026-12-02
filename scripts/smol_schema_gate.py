"""Pinned Smol Training Playbook schema gate. Never emit score values."""
import csv
import hashlib
import io
import json
import math
import sys
import urllib.request

REV = "9242b1e837f3e89178776dac0ef2d7634486ab3e"
BASE = f"https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook/resolve/{REV}/app/src/content/assets/data/"
FILES = {
    "attention_evals.csv": "26c1151c2f83c4894dfc2e896a6da6539797e9e6bf40939a2bc49ed773f8e723",
    "attention_loss.csv": "46dafcb1fb0e9c45fe0ec48a7d4283c3f925a922ddf560fe32969abfa02b95c9",
    "lr_evals.csv": "76e03662377c4fcb03e8e0096e9db44811e41b58a0836c9592dfc3fbdff1bc36",
    "lr_loss.csv": "c6227d14b8204c7e8b538e01c7c46346f9abce5a04ff1404bd20a8c4c76a9d1e",
}
CAP = 512 * 1024

def inspect(raw, expected):
    if len(raw) > CAP or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("size cap or checksum violation")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next(rows)
    if not header or len(set(header)) != len(header) or any(not h.strip() for h in header):
        raise ValueError("invalid header")
    count = 0
    missing = [0] * len(header)
    for row in rows:
        if len(row) != len(header):
            raise ValueError("nonrectangular data")
        count += 1
        for j, v in enumerate(row):
            missing[j] += not v.strip() or v.strip().lower() in {"nan", "null", "na"}
    if not count:
        raise ValueError("no observations")
    return {"bytes": len(raw), "sha256": expected, "rows": count,
            "columns": header, "missing_counts": dict(zip(header, missing))}


def coordinates(raw, filename):
    # Deliberately use only design columns, never loss/value.
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    groups = {}
    for row in rows:
        run = row["run_name"]
        metric = row.get("metric", "__loss__")
        token = float(row["tokens"])
        if not math.isfinite(token) or token < 0 or token != int(token):
            raise ValueError("invalid token coordinate")
        groups.setdefault((run, metric), []).append(int(token))
    result = []
    for (run, metric), times in sorted(groups.items()):
        coords = sorted(set(times))
        result.append({"run": run, "metric": metric,
                       "tokens": coords, "duplicates": len(times)-len(coords)})
    return result

def self_test():
    # Parser fixture only, not scientific data.
    raw = b"step,score\n1,\n2,0.123\n"
    h = hashlib.sha256(raw).hexdigest()
    result = inspect(raw, h)
    assert result["rows"] == 2 and result["missing_counts"]["score"] == 1
    assert "0.123" not in json.dumps(result)
    coords = coordinates(b"run_name,metric,tokens,value\na,m,10,0.123\na,m,20,0.456\n", "fixture")
    assert coords == [{"run":"a", "metric":"m", "tokens":[10,20], "duplicates":0}]
    for bad, digest in [(raw, "0"*64), (b"x,y\n1\n", None), (b"x,x\n1,2\n", None)]:
        try:
            inspect(bad, digest or hashlib.sha256(bad).hexdigest())
        except ValueError:
            pass
        else:
            raise AssertionError("invalid data accepted")

def main():
    self_test()
    if "--self-test" in sys.argv:
        print("schema gate self-test passed")
        return
    report = {"revision": REV, "files": {}, "errors": {}, "outcome_values_exported": False}
    for name, digest in FILES.items():
        try:
            req = urllib.request.Request(BASE + name, headers={"User-Agent": "intelligence-horizon-schema/1"})
            with urllib.request.urlopen(req, timeout=20) as response:
                raw = response.read(CAP + 1)
            report["files"][name] = inspect(raw, digest)
            report["files"][name]["coordinate_groups"] = coordinates(raw, name)
        except Exception as exc:
            # Do not echo data-dependent exception messages.
            report["errors"][name] = type(exc).__name__
    with open("smol_schema.json", "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    if report["errors"]:
        sys.exit(1)

if __name__ == "__main__":
    main()
