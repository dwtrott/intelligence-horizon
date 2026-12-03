"""Exploratory paired training-checkpoint audit; no future forecasts or held-out reads."""
import hashlib, json, math, sys, zipfile, csv, io
from fractions import Fraction
from collections import Counter

def main(artifact, aggregate):
    raw=open(artifact,'rb').read()
    assert hashlib.sha256(raw).hexdigest()=='9484af034058afdb4048cf8330626d3267f517fc78034f782783c33e7b775887'
    with zipfile.ZipFile(artifact) as z: d=json.loads(z.read('ada_item_moment.json'))
    assert d['identities_equal'] and not d['estimator_matches']
    rows=d['item_counts']; N=len(rows); n=64
    assert N==272 and len({r['id_sha256'] for r in rows})==N
    a=[r['step250'] for r in rows]; b=[r['step300'] for r in rows]
    assert all(type(x)==int and 0<=x<=n for x in a+b)
    def mean(x): return sum(x)/len(x)
    def q(c): return Fraction(c*(c-1),n*(n-1))
    def p(c): return Fraction(c,n)
    pa,pb=list(map(p,a)),list(map(p,b)); qa,qb=list(map(q,a)),list(map(q,b))
    delta=[y-x for x,y in zip(pa,pb)]
    naive=mean([x*x for x in delta]); noise=mean([x*x-u+y*y-v for x,u,y,v in zip(pa,qa,pb,qb)])
    adjusted=mean([u+v-2*x*y for x,u,y,v in zip(pa,qa,pb,qb)])
    assert adjusted==naive-noise
    # Conditional Fisher exact test for equal independent response probabilities at each item.
    def fisher(x,y):
        s=x+y; weights=[math.comb(n,k)*math.comb(n,s-k) for k in range(max(0,s-n),min(n,s)+1)]
        obs=math.comb(n,x)*math.comb(n,y)
        return Fraction(sum(w for w in weights if w<=obs),math.comb(2*n,s))
    pv=sorted((fisher(x,y),i) for i,(x,y) in enumerate(zip(a,b)))
    holm=[]
    for j,(v,i) in enumerate(pv):
        if v>Fraction(1,20*(N-j)): break
        holm.append(i)
    with zipfile.ZipFile(aggregate) as z: csvraw=z.read('reinforce_ada_minerva_math_passk_all5_20260312.csv')
    assert hashlib.sha256(csvraw).hexdigest()=='ff6dd28f7b0e283ea17cd65ff73d012d8e25cfc1064382828172abf2d94881c5'
    source={}
    for r in csv.DictReader(io.StringIO(csvraw.decode('utf-8-sig'))):
        if r['experiment']=='grpo_n8' and r['step'] in ('250','300') and r['k'] in ('1','2'):
            key=(int(r['step']),int(r['k'])); assert key not in source and int(r['num_samples'])==N
            source[key]=Fraction(r['pass_at_k'])
    assert len(source)==4
    recon={}
    for step,pv1,qv in [(250,pa,qa),(300,pb,qb)]:
        m=mean(pv1); s=2*m-mean(qv)
        recon[str(step)]={'raw_pass1':float(m),'raw_pass2':float(s),'published_pass1':float(source[step,1]),'published_pass2':float(source[step,2]),'pass1_gap':float(source[step,1]-m),'pass2_gap':float(source[step,2]-s),'correct_count':int(m*N*n),'published_implied_correct_count':round(source[step,1]*N*n)}
    return {'artifact_sha256':hashlib.sha256(raw).hexdigest(),'items':N,'responses_per_item_per_checkpoint':n,'reconstruction':recon,'mean_delta':float(mean(delta)),'observed_mean_squared_change':float(naive),'estimated_sampling_noise':float(noise),'noise_corrected_mean_squared_change':float(adjusted),'noise_corrected_rms_change':math.sqrt(max(0,float(adjusted))),'item_count_direction':{'up':sum(y>x for x,y in zip(a,b)),'down':sum(y<x for x,y in zip(a,b)),'equal':sum(y==x for x,y in zip(a,b))},'nominal_p_lt_05':sum(v<Fraction(1,20) for v,i in pv),'holm_05':len(holm),'holm_up':sum(b[i]>a[i] for i in holm),'holm_down':sum(b[i]<a[i] for i in holm),'holm_items':[{'id_sha256':rows[i]['id_sha256'],'step250':a[i],'step300':b[i],'p':float(fisher(a[i],b[i]))} for i in holm],'warning':'Exploratory two training checkpoints; independent Bernoulli assumption unverified, no sustained emergence or forecasting claim. Raw and aggregate revisions remain separate.'}
if __name__=='__main__':
    result=main(sys.argv[1],sys.argv[2]); open(sys.argv[3],'w').write(json.dumps(result,indent=2,sort_keys=True)+'\n')
