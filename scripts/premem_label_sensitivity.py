import hashlib, json, math, sys
from pathlib import Path

def load(path, sha):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    return json.loads(raw)

def ll(p,y):
    return -y*math.log(p)-(1-y)*math.log1p(-p)

def analyze(panel, diag):
    lookup = {(r['run'],r['step']):r['test'] for r in panel['panel']}
    assert len(lookup)==len(panel['panel'])
    output={}
    for h in (156,312):
        rows=diag['rows']; nr=len(set(r['run'] for r in rows))
        data=[]
        for r in rows:
            c,i,u=lookup[r['run'],r['origin']+h]['counts']; n=c+i+u
            assert abs(c/n-r['y'+str(h)])<1e-14
            w=1/(nr*sum(s['run']==r['run'] for s in rows))
            data.append((r,c,u,n,w))
        assert len({(r['run'],r['origin']+h) for r, *_ in data})==len(rows)
        assert abs(sum(w for *_,w in data)-1)<1e-14
        contrasts={}
        for a,b in [('history_loss_step','static'),('static','velocity'),('velocity','acceleration'),('persistence','acceleration')]:
            base=0; units=[]
            for r,c,u,n,w in data:
                p,q=[r['predictions'][m] for m in (a,b)]
                diff=lambda y:ll(p,y)-ll(q,y)
                base+=w*diff(c/n)
                s=w*(diff(1)-diff(0))/n
                assert abs(w*diff((c+u)/n)-w*diff(c/n)-s*u)<1e-14
                units.append((s,u))
            key=a+' minus '+b
            assert abs(base-diag['contrasts'][str(h)][key]['mean'])<1e-14
            lo=base+sum(min(0,s*u) for s,u in units)
            hi=base+sum(max(0,s*u) for s,u in units)
            sign=1 if base>=0 else -1
            remaining=abs(base); count=0; witness=[0]*len(units)
            for j,(s,u) in sorted(enumerate(units),key=lambda z:sign*z[1][0]):
                gain=-sign*s
                if gain<=0: break
                k=min(u, math.ceil(remaining/gain))
                count+=k; remaining-=gain*k; witness[j]=k
                if remaining<=0:
                    assert remaining+gain>0
                    break
            flip=count if remaining<=0 else None
            val=base+sum(s*k for (s,u),k in zip(units,witness))
            if flip is not None: assert sign*val<=1e-14
            contrasts[key]={'nominal':base,'bounds':[lo,hi],'min_flip_entries':flip,'witness':witness if flip is not None else None}
        calibration={m:[sum(w*(r['predictions'][m]-(c+u)/n) for r,c,u,n,w in data),sum(w*(r['predictions'][m]-c/n) for r,c,u,n,w in data)] for m in rows[0]['predictions']}
        output[str(h)]={'counts':[[r['run'],r['origin']+h,c,u,n] for r,c,u,n,w in data],'contrasts':contrasts,'bias_bounds':calibration}
    return output

if __name__=='__main__':
    p=load(sys.argv[1],'ba93646b06a667c771c44861c5499ef8b4b34916f1eb974f205ee6f29f6c42eb')
    d=load(sys.argv[2],'43cd431aa4d141ef1db2ca9088f8c534bccf9ed3151f7e7ad78ad849bc4877e4')
    Path(sys.argv[3]).write_text(json.dumps(analyze(p,d),indent=2,sort_keys=True)+'\n')
