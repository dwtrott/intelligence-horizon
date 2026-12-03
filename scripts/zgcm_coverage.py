"""Score-blind ZGCM coverage inventory, based on verified run 46635370171.
Only finite-coordinate presence and exact coordinate sets are persisted.
No imputation or interpolation. Two sampling budgets do not prove exhaustiveness.
"""
import hashlib, json, math, pathlib, sys, urllib.request
from olmo_sampled_coverage import QUERY
PROJECT='zgcm-1-reports'
ENTITY='zgcagi'
RUNS={
 'view-bench-pretrain-tokenstep-20260922-v1':('token_normalized_step',{
    'target':'eval/downstream/arc_challenge_test_mc_5shot_fast/accuracy',
    'arithmetic':'eval/downstream/basic_skills_arithmetic_rc_5shot/accuracy',
    'gold_math':'eval/downstream/minerva_math_500_gold_bpb_0shot/BPB',
    'validation_ce':'eval/lm/c4_en-validation/CE loss'}),
 'view-lite-pretrain-public-20260918-v1':('training_iteration',{
    'target':'report/pretrain/minerva_math',
    'gsm8k':'report/pretrain/gsm8k',
    'gsm_symbolic':'report/pretrain/gsm_symbolic',
    'arc':'report/pretrain/arc_challenge'})
}
def finite(v): return type(v) in (int,float) and math.isfinite(v)
def fetch(run,coord,key,budget):
    spec=json.dumps(dict(keys=['_step',coord,key],samples=budget))
    body=json.dumps(dict(query=QUERY,variables=dict(project=PROJECT,entity=ENTITY,name=run,specs=[spec]))).encode()
    req=urllib.request.Request('https://api.wandb.ai/graphql',data=body,headers={'Content-Type':'application/json','User-Agent':'intelligence-horizon-zgcm/1.0'})
    with urllib.request.urlopen(req,timeout=45) as f: data=json.load(f)
    if data.get('errors'): raise ValueError(str(data['errors'])[:400])
    rows=data['data']['project']['run']['sampledHistory'][0]
    if isinstance(rows,str): rows=json.loads(rows)
    points={}
    for row in rows:
        s,t,v=(row.get(k) for k in ('_step',coord,key))
        if not all(finite(i) for i in (s,t,v)): continue
        if int(s)!=s or int(t)!=t: raise ValueError('noninteger coordinate')
        if t in points and points[t]!=(s,v): raise ValueError('conflicting coordinate')
        points[int(t)]=(int(s),v)
    return points
def main(out):
    result={'status':'score_blind_sampled_coverage','inventory_run':46635370171,'runs':{}}
    for run,(coord,metrics) in RUNS.items():
        entry={'coordinate':coord,'metrics':{},'common':None}
        coverage={}
        for name,key in metrics.items():
            a,b=[fetch(run,coord,key,n) for n in (500,2000)]
            keys=sorted(b)
            if set(a)!=set(b): raise ValueError('sampling budgets disagree')
            entry['metrics'][name]={'key':key,'count':len(keys),'coordinate_sha256':hashlib.sha256(json.dumps(keys).encode()).hexdigest(),'coordinate_equals_logging_step':all(k==s for k,(s,v) in b.items())}
            coverage[name]=set(keys)
        entry['common']=sorted(set.intersection(*coverage.values()))
        result['runs'][run]=entry
        print(run,json.dumps(entry),flush=True)
    pathlib.Path(out).write_text(json.dumps(result,indent=2)+'\n')
    assert all(v['common'] for v in result['runs'].values()),'empty complete-case coverage'
if __name__=='__main__': main(sys.argv[1])
