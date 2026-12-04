import collections, hashlib, json, re, sys, zipfile
from pathlib import Path

def audit(records):
    groups=collections.defaultdict(list)
    mismatches=[]
    for r in records:
        expected='EleutherAI/'+r['run'].removesuffix('-seed0')
        args=r['config'].get('model_args') or ''
        fields=dict(re.findall(r'(?:^|,)([^=,]+)=([^,]+)',args))
        ok=(fields.get('pretrained')==expected and fields.get('revision')=='step'+str(r['step']) and r['model'].get('model_name')==expected)
        if not ok:
            mismatches.append({'run':r['run'],'step':r['step'],'path':r['path'],'expected':expected,'model_args':args,'model_name':r['model'].get('model_name'),'tasks':sorted(r['tasks'])})
        for task in r['tasks']:
            groups[r['run'],r['step'],task].append(ok)
    counts=collections.defaultdict(collections.Counter)
    for (_,_,task),flags in groups.items():
        counts[task]['groups']+=1
        counts[task]['no_valid_file']+=not any(flags)
        counts[task]['multiple_valid_files']+=sum(flags)>1
    return {'files':len(records),'valid_files':len(records)-len(mismatches),'mismatched_files':len(mismatches),'mismatches':mismatches,'task_groups':dict(sorted(counts.items()))}

if __name__=='__main__':
    raw=Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='90d15f22854cc61ff32a880140f8f42bb2ef69d0cc070593e3b301b6aefc2925'
    with zipfile.ZipFile(sys.argv[1]) as z:
        meta=z.read('metadata.json')
    assert hashlib.sha256(meta).hexdigest()=='4a654a311aec7a2c8867bb608f24ee41fbc5385824b4c9f9300a4b0b9d13c57e'
    out=audit(json.loads(meta)['sample'])
    Path(sys.argv[2]).write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
