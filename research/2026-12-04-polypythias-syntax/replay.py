"""Decode exact counts and replay frozen forecasting logic; no upstream access."""
import base64, hashlib, json, struct, zlib
from pathlib import Path
import forecast as f
p=Path(__file__).resolve().parent
raw=zlib.decompress(base64.b64decode((p/"panel-counts.zlib.b64").read_text()))
assert hashlib.sha256(raw).hexdigest()=="e930d18f2691b8ccb046ea0ac7ca9936ce5a31bf028de16c2a1d9c95198d66af"
vals=list(struct.iter_unpack("<4H",raw))
panel=[dict(size=s,seed=i,step=t,counts=list(v)) for (s,i,t),v in zip(((s,i,t) for s in f.SIZES for i in f.SEEDS for t in f.STEPS),vals)]
assert len(panel)==len(vals)==405
rows=f.features(panel)
expected=json.loads((p/"logged-summary.json").read_text())
out={}
for scale in (False,True):
    for event in (False,True):
        key=("scale" if scale else "seeds")+("_transition" if event else "_accuracy")
        rs,_=f.evaluate(rows,scale,event)
        out[key]=f.summary(rs)
        if expected[key] is None:assert out[key] is None
        else:
            for m in expected[key]["metrics"]:
                for k,v in expected[key]["metrics"][m].items():assert abs(out[key]["metrics"][m][k]-v)<1e-9,(key,m,k)
print(json.dumps(out,sort_keys=True,indent=2))
