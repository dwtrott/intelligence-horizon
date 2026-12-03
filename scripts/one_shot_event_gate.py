"""Retrospective feasibility only; fixed protocol at 40ac785d4abaa775d4b19fd8db8c0b9467ed395c."""
import hashlib, json, pathlib, sys, zipfile
from collections import Counter
PIN='8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0'
def read_panel(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z: raw=z.read('one_shot_panel.json')
    else: raw=pathlib.Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    return json.loads(raw)
def event(s,p):
    for i in range(2,len(s)):
        if s[i]-s[i-1]==s[i-1]-s[i-2]==20 and min(p[i-2:i+1])>=.25:
            return s[i]
    return None
def main(path,out):
    runs=[]; panel=read_panel(path)
    assert len(panel)==13 and len({d['run'] for d in panel})==13
    for d in panel:
        s,p=d['steps'],d['target']; g=d['group']
        assert len(s)==len(p) and s==list(range(0,s[-1]+1,20)) and all(0<=v<=1 for v in p)
        c=event(s,p)
        # Independent state-machine check, and prefix invariance at all eligible origins.
        streak=0; first=None
        for t,v in zip(s,p):
            streak=streak+1 if v>=.25 else 0
            if streak==3 and first is None: first=t
        assert c==first
        rows=[]
        for i,t in enumerate(s):
            if t<80 or (c is not None and c<=t): continue
            assert event(s[:i+1],p[:i+1]) is None
            if i+2>=len(s): continue
            assert s[i+2]==t+40
            split='train' if g!='base7B' and t+40<=240 else 'test' if g=='base7B' and t>=240 else None
            if split is None: continue
            y=int(c is not None and t<c<=t+40)
            assert y==int(event(s[:i+3],p[:i+3]) is not None)
            rows.append(dict(origin=t,destination=t+40,event=y,split=split))
        runs.append(dict(run=d['run'],group=g,last=s[-1],first_confirmation=c,rows=rows))
    summary={}
    for split in ('train','test'):
        rr=[(r,[x for x in r['rows'] if x['split']==split]) for r in runs]
        rr=[(r,x) for r,x in rr if x]
        pos=sum(any(y['event'] for y in x) for r,x in rr); neg=len(rr)-pos
        summary[split]=dict(at_risk_runs=len(rr),positive_runs=pos,negative_runs=neg,origins=sum(len(x) for r,x in rr),positive_origins=sum(y['event'] for r,x in rr for y in x))
    a,b=summary['train'],summary['test']
    passed=a['positive_runs']>=5 and a['negative_runs']>=5 and b['positive_runs']>=2 and b['negative_runs']>=2
    assert not passed or a['at_risk_runs']>=10
    groups={}
    for g in sorted({r['group'] for r in runs}):
        rr=[r for r in runs if r['group']==g]; groups[g]=dict(runs=len(rr),ever_confirmed=sum(r['first_confirmation'] is not None for r in rr),confirmation_by_240=sum(r['first_confirmation'] is not None and r['first_confirmation']<=240 for r in rr))
    result=dict(panel_sha256=PIN,threshold=.25,confirmation_count=3,horizon=40,groups=groups,summary=summary,gate_pass=passed,runs=runs,scope='observed aggregate proficiency proxy, retrospective; no model fit')
    pathlib.Path(out).write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},sort_keys=True))
if __name__=='__main__': main(*sys.argv[1:])
