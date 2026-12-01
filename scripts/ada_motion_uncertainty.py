"""Fixed-panel response-sampling uncertainty; exploratory, not a forecast."""
import hashlib, json, math, sys, zipfile
from fractions import Fraction as F

SHA = '9484af034058afdb4048cf8330626d3267f517fc78034f782783c33e7b775887'

def moment(c,n,k):
    return F(math.comb(c,k), math.comb(n,k))

def item(a,b,n):
    x,y = [moment(a,n,k) for k in range(5)], [moment(b,n,k) for k in range(5)]
    u = x[2]+y[2]-2*x[1]*y[1]
    d4 = sum((-1)**k*math.comb(4,k)*x[k]*y[4-k] for k in range(5))
    # E[U^2 - unbiased(delta^4)] = Var(U) for independent checkpoint samples.
    return u, u*u-d4

def audit(rows,n=64):
    uv = [item(r['step250'],r['step300'],n) for r in rows]
    N = len(uv)
    e = sum(u for u,v in uv)/N
    var = sum(v for u,v in uv)/N**2
    se = math.sqrt(float(var)) if var>=0 else None
    return dict(items=N,energy=float(e),unbiased_variance_estimate=float(var),
                sampling_se=se,normal_approx_95=[float(e)-1.95996398454*se,float(e)+1.95996398454*se] if se is not None else None,
                negative_item_variance_estimates=sum(v<0 for u,v in uv),
                largest_item_variance_share=float(max(v for u,v in uv)/sum(v for u,v in uv)) if var>0 else None)

def exact_self_check():
    # Exhaustive binomial expectation, rational arithmetic, not simulated data.
    n=5; a,b=F(1,3),F(3,5)
    eu=ev=eu2=F(0)
    for i in range(n+1):
        for j in range(n+1):
            pr=math.comb(n,i)*a**i*(1-a)**(n-i)*math.comb(n,j)*b**j*(1-b)**(n-j)
            u,v=item(i,j,n); eu+=pr*u; ev+=pr*v; eu2+=pr*u*u
    assert eu==(a-b)**2 and ev==eu2-eu**2

def main(path):
    assert hashlib.sha256(open(path,'rb').read()).hexdigest()==SHA
    with zipfile.ZipFile(path) as z: d=json.loads(z.read('ada_item_moment.json'))
    rows=d['item_counts']; assert d['identities_equal'] and len(rows)==len({r['id_sha256'] for r in rows})==272
    assert all(type(r[k]) is int and 0<=r[k]<=64 for r in rows for k in ('step250','step300'))
    exact_self_check()
    largest=max(rows,key=lambda r:abs(r['step300']-r['step250']))
    return dict(artifact_sha256=SHA,exact_expectation_self_check='passed',full=audit(rows),
                without_largest_change_posthoc=audit([r for r in rows if r!=largest]),
                warning='Fixed panel only: assumes independent Bernoulli samples within and across checkpoints and independent items. Normal interval approximate, not a population interval; removing largest observed change is post hoc. No held-out forecast.')

if __name__=='__main__':
    with open(sys.argv[2],'w') as f: json.dump(main(sys.argv[1]),f,indent=2,sort_keys=True); f.write('\n')
