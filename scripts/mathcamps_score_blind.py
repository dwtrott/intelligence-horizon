"""Inventory public MathCAMPS checkpoint support without inspecting correctness values."""
import collections, hashlib, json, re, urllib.request
REV="46593eb08001e0aa084a0a839195ce0a4615a45b"
BLOB="44c462dd83b7c6f5fb51d17e47fc3febc10c838d"
URL=f"https://raw.githubusercontent.com/gpoesia/mathcamps/{REV}/model-responses/v1/hf-pythia.json"
def main():
    with urllib.request.urlopen(URL, timeout=90) as f:
        raw=f.read(70_000_000)
    assert len(raw)==63_824_887, len(raw)
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==BLOB
    d=json.loads(raw)
    assert isinstance(d,dict)
    models={}
    keys=collections.Counter()
    types=collections.Counter()
    duplicates=0
    for r in d.values():
        assert isinstance(r,dict)
        keys.update(r.keys())
        model,standard,item=(r[k] for k in ("model","standard","problem"))
        assert all(isinstance(s,str) for s in (model,standard,item))
        types[type(r.get("correct")).__name__]+=1
        m=models.setdefault(model,{})
        st=m.setdefault(standard,{})
        if item in st: duplicates+=1
        followups=r.get("followups",{})
        assert isinstance(followups,dict)
        fs=tuple(sorted(str(v["problem"]) for v in followups.values()))
        st[item]=fs
    standards=sorted(set().union(*(set(m) for m in models.values())))
    model_counts={}
    for model,m in sorted(models.items()):
        model_counts[model]={"originals":sum(map(len,m.values())),
            "standards":{s:len(ids) for s,ids in sorted(m.items())},
            "nonempty_followups":sum(bool(f) for st in m.values() for f in st.values())}
    support={}
    for s in standards:
        sets=[set(m.get(s,{})) for m in models.values()]
        common=set.intersection(*sets)
        fixed_followup=sum(bool(next(iter(models.values()))[s][i]) and
            len({m[s][i] for m in models.values()})==1 for i in common)
        support[s]={"common_originals":len(common),"union_originals":len(set.union(*sets)),
                    "fixed_nonempty_followup_families":fixed_followup,
                    "common_id_sha256":hashlib.sha256(json.dumps(sorted(common)).encode()).hexdigest()}
    steps={m:int(v.group(1)) if (v:=re.search(r":step(\d+)$",m)) else None for m in models}
    out=dict(source=URL,blob=BLOB,sha256=hashlib.sha256(raw).hexdigest(),records=len(d),
             field_presence=dict(keys),correctness_types=dict(types),duplicates=duplicates,
             model_counts=model_counts,parsed_step_candidates=steps,support=support,
             scope="metadata only; no correctness values or response text retained")
    print(json.dumps(out,sort_keys=True,indent=2))
if __name__=="__main__": main()
