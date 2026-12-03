"""Exact perturbation sensitivity of archived MATH500 precursor derivatives.
No target outcomes or fitted forecasts used. Not a confidence interval.
Run: python math_derivative_sensitivity.py one-shot-math-transfer.zip
"""
import hashlib, json, sys, zipfile
from fractions import Fraction as F
from collections import defaultdict

def main(path):
    with zipfile.ZipFile(path) as z:
        raw=z.read('one_shot_panel.json')
    assert hashlib.sha256(raw).hexdigest()=='8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0'
    # LS polynomial derivative weights at zero, x=(-4,-3,-2,-1,0).
    # Verify moment conditions and membership in the quadratic row space.
    x=list(range(-4,1))
    weights={'velocity': [F(26,70),F(-27,70),F(-40,70),F(-13,70),F(54,70)],
             'acceleration':[F(2,7),F(-1,7),F(-2,7),F(-1,7),F(2,7)]}
    # Exact independent least squares normal equation verification.
    for name,w in weights.items():
        assert [sum(a*b**k for a,b in zip(w,x)) for k in range(3)]==([0,1,0] if name=='velocity' else [0,0,2])
        assert all(w[i+3]-3*w[i+2]+3*w[i+1]-w[i]==0 for i in range(2))
    rows=defaultdict(list)
    for run in json.loads(raw)['runs'] if isinstance(json.loads(raw),dict) else json.loads(raw):
        steps=run['steps']; vals=run['precursor']
        for i in range(4,len(steps)-2):
            t=steps[i]; dest=steps[i+2]
            if steps[i-4:i+3]!=list(range(t-80,t+41,20)): continue
            cohort='train' if run['group']!='base7B' and dest<=240 else 'test' if run['group']=='base7B' and t>=240 else None
            if cohort is None: continue
            counts=[round(v*500) for v in vals[i-4:i+1]]
            assert all(abs(v*500-n)<1e-9 for v,n in zip(vals[i-4:i+1],counts))
            record={'run':run['run'],'group':run['group'],'origin':t,'counts':counts,'derivatives':{}}
            for name,w in weights.items():
                center=sum(a*n for a,n in zip(w,counts))/500
                item={'value':float(center),'robust':{}}
                for k in (1,5,10):
                    # Sharp extrema over independent integer grade changes, clipped to [0,500].
                    lo=sum(a*(max(0,n-k) if a>=0 else min(500,n+k)) for a,n in zip(w,counts))/500
                    hi=sum(a*(min(500,n+k) if a>=0 else max(0,n-k)) for a,n in zip(w,counts))/500
                    assert lo<=center<=hi
                    item['robust'][str(k)]=bool(lo>0 or hi<0)
                record['derivatives'][name]=item
            rows[cohort].append(record)
    assert len(rows['train'])==56 and len(rows['test'])==124
    summary={c:{'n':len(rr),'counts':{name:{str(k):sum(r['derivatives'][name]['robust'][str(k)] for r in rr) for k in (1,5,10)} for name in weights}} for c,rr in rows.items()}
    print(json.dumps({'scope':'sharp sign sensitivity, not estimated grading errors or statistical confidence; derivatives per 20 steps; no target outcomes used','input_sha256':hashlib.sha256(raw).hexdigest(),'weights':{n:[str(a) for a in w] for n,w in weights.items()},'summary':summary,'rows':rows},sort_keys=True,indent=2))
if __name__=='__main__': main(sys.argv[1])
