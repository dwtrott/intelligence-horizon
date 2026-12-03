"""Training-side diagnostic: exact conditional null and noise sensitivity, not a forecast."""
import hashlib, json, math, sys, zipfile
from fractions import Fraction as F

SHA='9484af034058afdb4048cf8330626d3267f517fc78034f782783c33e7b775887'
def audit(rows):
    n=64; N=len(rows)
    pairs=[(r['step250'],r['step300']) for r in rows]
    assert all(type(x)==int and 0<=x<=n for ab in pairs for x in ab)
    mean=lambda xs: sum(xs)/N
    delta=[F(b-a,n) for a,b in pairs]
    va=[F(a*(n-a),n*n*(n-1)) for a,b in pairs]
    vb=[F(b*(n-b),n*n*(n-1)) for a,b in pairs]
    noise=mean([a+b for a,b in zip(va,vb)])
    energy=mean([d*d for d in delta])-noise
    drift2=mean(delta)**2-noise/N
    dispersion=energy-drift2
    # Exact conditional distributions under equality of each item's probabilities.
    # Conditional on a+b, a is Hypergeom(2n,a+b,n); assume independent items.
    obs=sum((b-a)**2 for a,b in pairs)
    pmfs=[]
    for a,b in pairs:
        s=a+b; den=math.comb(2*n,s); p={}
        for k in range(max(0,s-n),min(n,s)+1):
            z=(s-2*k)**2; p[z]=p.get(z,0)+math.comb(n,k)*math.comb(n,s-k)
        assert sum(p.values())==den
        pmfs.append([(z,w/den) for z,w in sorted(p.items())])
    expected=sum(sum(z*w for z,w in p) for p in pmfs)
    # Exact support convolution with nonnegative floating arithmetic; tail is summed directly.
    # numpy is used only for deterministic convolution, not sampling.
    import numpy as np
    # Each even-total item contributes a multiple of 4; each odd-total item contributes 1 mod 4.
    offset=sum((a+b)%2 for a,b in pairs); dist=np.array([1.0])
    for p in pmfs:
        base=p[0][0]; assert base in (0,1)
        q=np.zeros((p[-1][0]-base)//4+1)
        for z,w in p: q[(z-base)//4]=w
        dist=np.convolve(dist,q)
    assert (obs-offset)%4==0 and abs(dist.sum()-1)<1e-10
    tail=float(dist[(obs-offset)//4:].sum())
    cross=mean([math.sqrt(float(a*b)) for a,b in zip(va,vb)])
    return {'items':N,'mean_delta':float(mean(delta)),'corrected_energy':float(energy),
            'corrected_squared_drift':float(drift2),'corrected_change_dispersion':float(dispersion),
            'dispersion_share':float(dispersion/energy) if energy else None,
            'conditional_observed_count_energy':obs,'conditional_expected_count_energy':expected,
            'conditional_global_p':tail,'convolution_mass':float(dist.sum()),
            'rho_to_zero_energy_plugin':-float(energy)/(2*cross) if cross else None,
            'cross_checkpoint_rho_sensitivity':{str(r):float(energy)+2*r*cross for r in (-1,-.5,0,.5,1)}}

def main(path):
    raw=open(path,'rb').read(); assert hashlib.sha256(raw).hexdigest()==SHA
    with zipfile.ZipFile(path) as z: d=json.loads(z.read('ada_item_moment.json'))
    rows=d['item_counts']; assert d['identities_equal'] and len(rows)==len({r['id_sha256'] for r in rows})==272
    largest=max(rows,key=lambda r:abs(r['step300']-r['step250']))
    return {'artifact_sha256':SHA,'full':audit(rows),'without_largest_change_exploratory':audit([r for r in rows if r!=largest]),
            'removed_id':largest['id_sha256'],'warning':'Conditional global test assumes independent Bernoulli responses and independent items, unverified. Removing the largest observed change is post hoc, not a valid nominal test. Correlation sensitivity is a plug-in scenario, not an identified covariance or confidence interval. Training-side only.'}
if __name__=='__main__':
    with open(sys.argv[2],'w') as f: json.dump(main(sys.argv[1]),f,indent=2,sort_keys=True); f.write('\n')
