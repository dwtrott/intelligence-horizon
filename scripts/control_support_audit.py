"""Audit archived coordinates without fitting or selecting on outcomes."""
import json, zipfile, sys, hashlib, collections
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
def readzip(name,member):
    with zipfile.ZipFile(root/name) as z: return z.read(member)
raw=readzip('one-shot-coordinate-gate.zip','one_shot_coordinate_gate.json')
panel=readzip('one-shot-math-transfer.zip','one_shot_panel.json')
event=(root/'one_shot_event_gate.json').read_bytes()
meta={r['run']:r for r in json.loads(raw)['runs']}
assert json.loads(event)['panel_sha256']==hashlib.sha256(panel).hexdigest()
rows=[]
for p in json.loads(panel):
    r=meta[p['run']]; steps=p['steps']; assert steps==r['common_eval_steps']
    # Only coordinates present in both sampling budgets; remove reported conflicts.
    def usable(k):
        a,b=(r['budgets'][str(n)][k] for n in [2000,4000])
        return (set(a['steps']) & set(b['steps']))-set(a['conflicting_steps'])-set(b['conflicting_steps'])
    loss,tok,stamp=map(usable,['policy_loss','tokens_per_record','timestamp'])
    for j,t in enumerate(steps):
        if j<4 or t+40 not in steps: continue
        split=('train' if t+40<=240 else 'small_late') if p['group']!='base7B' else ('test' if t>=240 else 'excluded')
        if split=='excluded': continue
        both=loss&tok
        prior=max((s for s in both if s<t),default=None)
        rows.append(dict(run=p['run'],group=p['group'],split=split,origin=t,same_step=t in both,prior_within_20=prior is not None and t-prior<=20,prior_step=prior,origin_timestamp_coordinate=t in stamp,full_prior_token_coordinates=set(range(1,t+1))<=tok))
summary={}
for split in sorted({r['split'] for r in rows}):
    rr=[r for r in rows if r['split']==split]; s={'origins':len(rr),'runs':len({r['run'] for r in rr})}
    for k in ['same_step','prior_within_20','origin_timestamp_coordinate','full_prior_token_coordinates']:
        s[k]=sum(r[k] for r in rr); s[k+'_runs']=len({r['run'] for r in rr if r[k]})
    summary[split]=s
out=dict(scope='coordinate-only support; actor loss is not held-out CE; balanced_max is not cumulative tokens or FLOPs; timestamps values not archived; no score fitting',inputs={k:hashlib.sha256(v).hexdigest() for k,v in [('coordinates',raw),('panel',panel),('events',event)]},summary=summary,rows=rows)
print(json.dumps(out,sort_keys=True,indent=2))
