"""Offline replay of frozen forecast from exact archived numerical checkpoint panel.
From repository root:
  python scripts/replay_olmo2_math_generation_panel.py > results.json
  python scripts/verify_olmo2_math_generation.py results.json
This bypasses upstream acquisition only; see original script for source authentication.
"""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import olmo2_math_generation as frozen

p = Path(__file__).resolve().parents[1] / "results/olmo2_math_generation_panel.json.gz.b64"
raw = gzip.decompress(base64.b64decode(p.read_text().strip(), validate=True))
assert hashlib.sha256(raw).hexdigest() == "78a5ab2915695aae1f0dfe23dac01780db7f3728fdfe0caa4e6cc7fa859d27df"
panel = {int(k): v for k,v in json.loads(raw).items()}
assert len(panel) == 117
frozen.load = lambda _: panel
frozen.sys.argv = [__file__, str(p)]
frozen.main()
