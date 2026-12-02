"""Metadata-only inventory of the pinned Open-sci-ref logs; no score values emitted."""
import hashlib
import json
import pathlib
import tarfile
import urllib.request
import csv
import io

REV = "f86ebfa5c025c864a96a141b9407fee4083d472d"
SHA = "8abfde159e8a6c0433a2d00af617e498ce628b55deedcea32f8c66af1d3ef8f8"
SIZE = 44177653
URL = f"https://huggingface.co/datasets/open-sci/open-sci-ref-0.01-logs/resolve/{REV}/logs.tar.gz"

def inventory(path):
    assert path.stat().st_size == SIZE, "archive size mismatch"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    assert h.hexdigest() == SHA, "archive checksum mismatch"
    entries = []
    total = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            total += member.size
            assert total <= 2_000_000_000 and len(entries) < 100_000
            record = {"path": member.name, "bytes": member.size}
            # Only schema of explicit CSV headers; do not emit any data rows.
            if member.name.lower().endswith(".csv"):
                f = archive.extractfile(member)
                line = f.readline(65537)
                if len(line) <= 65536:
                    record["header"] = next(csv.reader([line.decode("utf-8-sig", errors="replace")]), [])
            entries.append(record)
    return {"revision": REV, "sha256": SHA, "compressed_bytes": SIZE,
            "regular_files": len(entries), "uncompressed_bytes": total,
            "entries": sorted(entries, key=lambda r: r["path"])}

def main():
    path = pathlib.Path("open_sci_logs.tar.gz")
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=90) as src, path.open("wb") as dst:
            remaining = SIZE
            while remaining:
                block = src.read(min(remaining, 1024*1024))
                if not block:
                    raise IOError("truncated archive")
                dst.write(block)
                remaining -= len(block)
            if src.read(1):
                raise IOError("archive exceeds declared size")
    result = inventory(path)
    pathlib.Path("open_sci_inventory.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print("Verified bytes:", SIZE, "regular files:", result["regular_files"])

if __name__ == "__main__":
    main()
