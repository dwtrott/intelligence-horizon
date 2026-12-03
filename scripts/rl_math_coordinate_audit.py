"""Inventory finite checkpoint-coordinate coverage only; no benchmark scores retained.
Logging steps are not assumed to be training steps. Never merge runs by name.
"""
import json, math, hashlib, pathlib, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from olmo_sampled_coverage import QUERY

EARLY=['vai3lh0e','usqk205v','qd9cdbu5','onpbiknf','qljgjo7e','p3aqczsf']
MODERN=['ow47vvon','2tm54kh5','0qjd0wap','rvyb9wrn','3amg1pkl']
DEEP=['owwdhljy','iklki6k0','2h1sn79d','rq8r5vf8','wgq08gza']
SPECS=[
 ('verl-org','DAPO Reproduction on verl',EARLY,{'aime':'val/acc/mean/MATH##AIME','gpqa':'val/acc/mean/GPQA','aime_responses':'val/acc/n_resps/MATH##AIME','gpqa_responses':'val/acc/n_resps/GPQA'}),
 ('verl-org','DAPO Reproduction on verl',MODERN,{'target':'val-core/math_dapo/acc/mean@32','tokens_per_record':'perf/total_num_tokens','best2':'val-aux/math_dapo/acc/best@2/mean'}),
 ('mluo','deepscaler-1.5b',DEEP,{'target':'val/test_score/'})]
BUDGETS=(2000,4000)
def finite(v):
    return type(v) in (int,float) and math.isfinite(v)
def fetch(entity,project,run,metrics,budget):
    specs=[json.dumps(dict(keys=['_step',k],samples=budget)) for k in metrics.values()]
    body=json.dumps(dict(query=QUERY,variables=dict(project=project,entity=entity,name=run,specs=specs))).encode()
    req=urllib.request.Request('https://api.wandb.ai/graphql',data=body,headers={'Content-Type':'application/json','User-Agent':'intelligence-horizon-math-coverage/1.0'})
    with urllib.request.urlopen(req,timeout=35) as f: data=json.load(f)
    if data.get('errors'): raise ValueError('GraphQL error')
    histories=data['data']['project']['run']['sampledHistory']
    if len(histories)!=len(metrics): raise ValueError('spec count mismatch')
    result={}
    for (n,k),rows in zip(metrics.items(),histories):
        if isinstance(rows,str): rows=json.loads(rows)
        if not isinstance(rows,list): raise ValueError('invalid history')
        seen={}; conflicts=set()
        for row in rows:
            s,v=row.get('_step'),row.get(k)
            if not finite(s) or int(s)!=s or not finite(v): continue
            s=int(s)
            if s in seen and seen[s]!=v: conflicts.add(s)
            seen[s]=v
        result[n]=dict(steps=sorted(seen),conflicting_steps=sorted(conflicts),returned_rows=len(rows),at_or_above_budget=len(rows)>=budget)
    return result
def audit(args):
    entity,project,run,metrics=args
    out=dict(entity=entity,project=project,run=run,metrics=metrics,budgets={})
    for b in BUDGETS:
        try: out['budgets'][str(b)]=fetch(entity,project,run,metrics,b)
        except Exception as e: out['budgets'][str(b)]={'error_type':type(e).__name__}
    a,b=[out['budgets'][str(k)] for k in BUDGETS]
    if any('error_type' in x for x in (a,b)): return out
    out['agreement']={n:a[n]['steps']==b[n]['steps'] and not a[n]['conflicting_steps'] and not b[n]['conflicting_steps'] and not a[n]['at_or_above_budget'] and not b[n]['at_or_above_budget'] for n in metrics}
    out['intersection']=sorted(set.intersection(*(set(b[n]['steps']) for n in metrics)))
    if 'aime' in metrics:
        out['aime_gpqa_intersection']=sorted(set(b['aime']['steps'])&set(b['gpqa']['steps']))
    if 'target' in metrics and 'tokens_per_record' in metrics:
        out['target_token_intersection']=sorted(set(b['target']['steps'])&set(b['tokens_per_record']['steps']))
    return out
def main(path):
    args=[(e,p,r,m) for e,p,rs,m in SPECS for r in rs]
    with ThreadPoolExecutor(max_workers=4) as pool: runs=list(pool.map(audit,args))
    result=dict(scope='score-blind sampled coverage; matching budgets do not prove exhaustive history; logging coordinates not validated; no lineage or protocol equivalence inferred',runs=runs)
    pathlib.Path(path).write_text(json.dumps(result,indent=2)+'\n')
    for r in runs:
        print(r['run'],r.get('agreement'),len(r.get('intersection',[])),len(r.get('aime_gpqa_intersection',[])),len(r.get('target_token_intersection',[])),flush=True)
    if not any('agreement' in r for r in runs): raise RuntimeError('all acquisition requests failed')
if __name__=='__main__': main(sys.argv[1])
