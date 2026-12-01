"""Audit two training-side scored checkpoints, never emit response or problem text."""
import hashlib, json, math, sys, urllib.request
REV="60221d1033262a41896415e41fff07b5205490c5"
BASE="https://huggingface.co/datasets/hendrydong/reinforce-ada-raw-eval/resolve/"+REV+"/grpo_n8/minerva_math/"
CAP=64*1024*1024
EXPECTED={250:(.2675206801470588,.3606953197945845),300:(.2715418198529412,.3614503092903828)}
def read(step):
    req=urllib.request.Request(BASE+f"global_step_{step}/merged_data_score.jsonl",headers={"Accept-Encoding":"identity","User-Agent":"intelligence-horizon-item-audit/1"})
    with urllib.request.urlopen(req,timeout=60) as f:
        assert f.status==200
        if f.headers.get("Content-Length"): assert int(f.headers["Content-Length"])<=CAP
        raw=f.read(CAP+1)
    assert len(raw)<=CAP
    d={}
    for line in raw.splitlines():
        if not line.strip(): continue
        r=json.loads(line); assert isinstance(r["problem"],str) and isinstance(r["gt"],str)
        key=hashlib.sha256(json.dumps([r["problem"],r["gt"]],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        scores=r["scores"]; assert len(scores)==len(r["responses"])==64 and all(isinstance(s,(float,int)) and s in (0,1) for s in scores)
        assert key not in d
        d[key]=int(sum(scores))
    assert len(d)==272
    n=64; N=len(d); p=[c/n for c in d.values()]; q=[c*(c-1)/(n*(n-1)) for c in d.values()]
    mean=sum(p)/N; second=sum(q)/N; pass2=2*mean-second
    # Correct for the sampling variance of the estimated grand mean.
    correction=sum(x*x-z for x,z in zip(p,q))/(N*N)
    proxy=second-mean*mean
    return d,{"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"items":N,"responses_per_item":n,"pass1":mean,"pass2":pass2,"published":EXPECTED[step],"absolute_errors":[abs(mean-EXPECTED[step][0]),abs(pass2-EXPECTED[step][1])],"moment_proxy":proxy,"mean_square_bias_correction":correction,"corrected_variance":proxy+correction,"item_counts_histogram":[list(d.values()).count(c) for c in range(n+1)]}
def main():
    a,x=read(250); b,y=read(300); common=set(a)&set(b)
    out={"revision":REV,"checkpoints":{"250":x,"300":y},"matched_items":len(common),"identities_equal":a.keys()==b.keys(),"estimator_matches":all(e<1e-10 for z in (x,y) for e in z["absolute_errors"])}
    if a.keys()==b.keys():
        out["paired_count_change_histogram"]={str(i):sum(b[k]-a[k]==i for k in common) for i in range(-64,65)}
        out["item_counts"]=[{"id_sha256":k,"step250":a[k],"step300":b[k]} for k in sorted(common)]
    with open(sys.argv[1],"w") as f: json.dump(out,f,indent=2,sort_keys=True); f.write("\n")
    if not out["identities_equal"] or not out["estimator_matches"]: raise RuntimeError("Item identity or published estimator mismatch; inspect artifact before any held-out acquisition")
if __name__=="__main__": main()
