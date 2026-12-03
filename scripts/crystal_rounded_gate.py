"""Separate rounded-percent hypothesis; training diagnostic informed, test blind."""
import hashlib, json
from pathlib import Path
from crystal_unit_lattice_gate import acquire, COUNTS, STEPS, CUTOFF
from crystal_checkpoint_order_pilot import run, write
PIN="ac49a9353db2a52c86d449b65355b8c74087af90403949fa550b8ed2e105881f"
def diagnostic(v,n):
    errors=[abs(x-round(100*round(n*x/100)/n,3)) for x in v]
    return dict(n=n,distinct=len(set(v)),above_one=any(x>1 for x in v),max_rounding_error=max(errors),passed=all(0<=x<=100 for x in v) and max(errors)<=1e-9)
def gate(raw):
    assert raw["steps"]==STEPS
    digest=hashlib.sha256((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest()
    assert digest==PIN, "raw history drift"
    tr=[i for i,s in enumerate(STEPS) if s<=CUTOFF]
    te=[i for i,s in enumerate(STEPS) if s>CUTOFF]
    checks={k:diagnostic([raw["metrics"][k][i] for i in tr],n) for k,n in COUNTS.items()}
    audit=dict(raw_sha256=digest,training=checks,training_coordinates=len(tr))
    if not all(c["passed"] and c["distinct"]>=10 and c["above_one"] for c in checks.values()):
        return None,dict(audit,status="rejected_rounded_training_gate")
    test={k:diagnostic([raw["metrics"][k][i] for i in te],n)["passed"] for k,n in COUNTS.items()}
    if not all(test.values()): return None,dict(audit,status="rejected_rounded_test_validation",test_validation=test)
    panel=dict(raw,metrics={k:[v/(100 if k in COUNTS else 1) for v in values] for k,values in raw["metrics"].items()})
    return panel,dict(audit,status="passed_conditional_rounded_lattice",test_validation=test)
if __name__=="__main__":
    raw=acquire(2000)
    assert raw==acquire(4000)
    panel,audit=gate(raw)
    write("crystal_rounded_audit.json",audit)
    print("UNIT_AUDIT "+json.dumps(audit,sort_keys=True))
    if panel is not None:
        write("crystal_raw.json",raw)
        write("crystal_panel.json",panel)
        result=run(panel)
        result["input_sha256"]=hashlib.sha256(Path("crystal_panel.json").read_bytes()).hexdigest()
        write("crystal_results.json",result)
        write("crystal_results_repeat.json",dict(run(panel),input_sha256=result["input_sha256"]))
        assert Path("crystal_results.json").read_bytes()==Path("crystal_results_repeat.json").read_bytes()
        for p in ("crystal_raw.json","crystal_panel.json","crystal_results.json"):
            print("ARCHIVE "+p+" "+Path(p).read_text().strip())
