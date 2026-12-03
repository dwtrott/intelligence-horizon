"""Score-blind geometry audit of the frozen CrystalCoder Phase 2 split.
Usage: python crystal_geometry_audit.py crystal-checkpoint-gate.zip
Units: 3000 logged steps, not physical compute. No benchmark outcomes used.
"""
import hashlib, json, sys, zipfile, math, statistics
from fractions import Fraction as F


def solve(A,b):
    M=[list(map(F,r))+[F(v)] for r,v in zip(A,b)]
    for j in range(len(M)):
        i=next(i for i in range(j,len(M)) if M[i][j]); M[i],M[j]=M[j],M[i]
        v=M[j][j]; M[j]=[a/v for a in M[j]]
        for i in range(len(M)):
            if i!=j:
                v=M[i][j]; M[i]=[a-v*b for a,b in zip(M[i],M[j])]
    return [r[-1] for r in M]


def weights(x,m):
    G=[[sum(t**(j+k) for t in x) for k in range(3)] for j in range(3)]
    beta=solve(G,m)
    w=[sum(beta[k]*t**k for k in range(3)) for t in x]
    assert [sum(a*t**k for a,t in zip(w,x)) for k in range(3)]==list(m)
    return w


def norm(w):
    return {'l1':float(sum(map(abs,w))), 'l2':math.sqrt(float(sum(a*a for a in w)))}


def main(path):
    with zipfile.ZipFile(path) as z: raw=z.read('crystal_checkpoint_gate.json')
    digest=hashlib.sha256(raw).hexdigest()
    assert digest=='efb75ef09defde00efd77b0b78a8639903ff84f2d77db0c686a74772aa677cfb'
    phase=next(r for r in json.loads(raw)['summary'] if r['phase']=='2')
    common=phase['common']; split=phase['candidate_split']; assert split['cutoff']==208721
    ref=list(map(F,range(-4,1))); rv=weights(ref,[0,1,0]); ra=weights(ref,[0,0,2])
    records={}
    for cohort,n in [('train',36),('test',23)]:
        rows=[]; assert len(split[cohort])==n
        for origin,dest in split[cohort]:
            i=common.index(origin); hist=common[i-4:i+1]
            assert len(hist)==5 and common[i+2]==dest and hist[-1]==origin
            assert dest<=split['cutoff'] if cohort=='train' else origin>=split['cutoff']
            x=[F(t-origin,3000) for t in hist]; h=F(dest-origin,3000)
            v=weights(x,[0,1,0]); a=weights(x,[0,0,2]); inc=weights(x,[0,h,h*h]); extrap=weights(x,[1,h,h*h])
            assert inc==[h*b+h*h*c/2 for b,c in zip(v,a)]
            assert extrap==[b+c for b,c in zip(weights(x,[1,0,0]),inc)]
            # A physical-coordinate linear trend of unit slope has zero true acceleration.
            # Row-index weights can nevertheless report a nonzero acceleration.
            false_a=sum(w*t for w,t in zip(ra,x)); false_v=sum(w*t for w,t in zip(rv,x))-1
            rows.append(dict(origin=origin,destination=dest,history=hist,h=float(h),irregular=x!=ref,
                row_index_linear_velocity_error=float(false_v),row_index_linear_false_acceleration=float(false_a),
                velocity=norm(v),acceleration=norm(a),increment=norm(inc),extrapolation=norm(extrap)))
        records[cohort]=rows
    def summarize(rows):
        def stats(v): return dict(min=min(v),median=statistics.median(v),max=max(v))
        return dict(n=len(rows),irregular=sum(r['irregular'] for r in rows),
                    false_acceleration=sum(r['row_index_linear_false_acceleration']!=0 for r in rows),
                    max_abs_false_acceleration=max(abs(r['row_index_linear_false_acceleration']) for r in rows),
                    h=stats([r['h'] for r in rows]),
                    gains={k:{p:stats([r[k][p] for r in rows]) for p in ('l1','l2')} for k in ('velocity','acceleration','increment','extrapolation')})
    print(json.dumps({'scope':'coordinate-only sensitivity; no outcome or noise distribution estimated; not forecast performance',
        'input_sha256':digest,'units':'3000 logged steps','regular':{'velocity':norm(rv),'acceleration':norm(ra)},
        'summary':{k:summarize(v) for k,v in records.items()},'records':records},sort_keys=True,indent=2))


if __name__=='__main__': main(sys.argv[1])
