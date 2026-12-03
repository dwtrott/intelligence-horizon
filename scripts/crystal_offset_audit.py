"""Audit checkpoint ID translations; no score values used."""
import hashlib,json,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1]); assert hashlib.sha256(p.read_bytes()).hexdigest()=='97b6d78b339263650ee300e85d33371140ad4f6e218e0e933b31da6e3e660940'
with zipfile.ZipFile(p) as z: raw=z.read('crystal_checkpoint_gate.json')
assert hashlib.sha256(raw).hexdigest()=='efb75ef09defde00efd77b0b78a8639903ff84f2d77db0c686a74772aa677cfb'
d=json.loads(raw); out=[]; offset=0
for phase in ('1','2','3'):
    s=next(x for x in d['summary'] if x['phase']==phase)
    a=set(s['common']); matches={}
    for name,refs in d['refs'].items():
        b={int(x['name'].split('_')[-1]) for x in refs if x['name'].startswith('CrystalCoder_phase'+phase+'_checkpoint_')}
        assert b
        shifted={x+offset for x in b}
        matches[name]={'refs':len(b),'direct':len(a&b),'shifted':len(a&shifted),'equal_sets':a==shifted,'step_range':[min(b),max(b)]}
        assert a==shifted
    tr=next(x for x in d['runs'] if x['phase']==phase and x['kind']=='train')
    loss={}
    for budget,m in tr['budgets'].items():
        b=set(m['loss']['steps'])
        loss[budget]={'sampled':len(b),'range':[min(b),max(b)],'direct_overlap':len(a&b),'subtract_offset_overlap':len({x-offset for x in a}&b)}
    out.append({'phase':phase,'offset':offset,'eval_count':len(a),'ref_matches':matches,'loss':loss,'candidate_split':s['candidate_split'],'eval_steps':sorted(a)})
    offset=max(a)
print(json.dumps({'scope':'coordinate identity candidate, no assertion of evaluation availability or loss alignment; offsets are cumulative endpoint hypothesis; no scores','phases':out},sort_keys=True,indent=2))
