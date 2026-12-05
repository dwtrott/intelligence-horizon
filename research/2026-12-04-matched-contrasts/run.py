import hashlib,json,sys,zipfile,itertools
from pathlib import Path
import numpy as np
src=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
P=json.loads(zipfile.ZipFile(src).read('panel.json')); D={(r['size'],r['seed'],r['step']):np.array(r['counts'])/1000 for r in P};assert len(D)==405
steps=sorted({k[2] for k in D}); sizes=[14,31,70]; seeds=list(range(1,10)); pairs=[(1,2),(3,4),(5,6),(7,8)]; modes=['zero','persistence','historical','null','additive','interactions']
def features(n,t,v,x):
    a=x[0];return np.array([a,a*a,a*np.log(n),a*np.log(t),a*np.log(v-t),*x[1:],*(x[1:]**2),*[x[i]*x[j] for i in range(4) for j in range(i+1,4)]])
def rows(ss,train):
    return [(n,a,b,t,v) for n in sizes for a,b in itertools.combinations(ss,2) for t,v in zip(steps,steps[1:]) if (60000<=t and v<=100000 if train else t>=100000)]
def xrow(r):
    n,a,b,t,v=r;return features(n,t,v,D[n,a,t])-features(n,t,v,D[n,b,t])
def target(r,dest):
    n,a,b,t,v=r;return dest[n,a,v][0]-dest[n,b,v][0]
def fit(ss,dest):
    rr=rows(ss,True);X=np.array([xrow(r) for r in rr]);y=np.array([target(r,dest) for r in rr]);scale=np.sqrt(np.mean(X*X,axis=0));assert min(scale)>0;X=X/scale
    co={}
    for mode,k in zip(modes[3:],[5,11,17]):
        z=X[:,:k];co[mode]=np.linalg.solve(z.T@z/len(z)+.01*np.eye(k),z.T@y/len(z))
    residual=X[:,11:]-X[:,:11]@np.linalg.lstsq(X[:,:11],X[:,11:],rcond=None)[0]
    return scale,co,np.linalg.svd(residual,compute_uv=False).tolist()
def predict(r,model):
    n,a,b,t,v=r;scale,co,_=model;z=xrow(r)/scale;h=[s for s in steps if s<=t][-5:];p=np.array([0,D[n,a,t][0]-D[n,b,t][0],np.mean([D[n,a,s][0]-D[n,b,s][0] for s in h]),*[z[:len(c)]@c for c in co.values()]]);return np.clip(p,-1,1)
def execute(dest):
    records=[];diagnostics=[]
    for j,pair in enumerate(pairs):
        tr=[s for s in seeds if s not in pair];model=fit(tr,dest);diagnostics.append(model[2]);res=[]
        for inner in pairs:
            if inner==pair:continue
            fm=fit([s for s in tr if s not in inner],dest)
            for r in rows(inner,True):res.append(target(r,dest)-predict(r,fm))
        res=np.array(res);res=np.concatenate([res,-res]);assert len(res)==72
        for r in rows(pair,False):
            p=predict(r,model);n,a,b,t,v=r;assert np.max(abs(p+predict((n,b,a,t,v),model)))<1e-12
            y=target(r,dest);origin=p[1];prob=(1+np.sum(abs(np.clip(p+res,-1,1)-origin)>=.02,axis=0))/(len(res)+2)
            records.append([j,n,t,v,float(y),*p.tolist(),*prob.tolist()])
    return np.array(records),diagnostics
R,diag=execute(D);assert len(R)==48
mut={k:(1-v if k[2]>100000 else v) for k,v in D.items()};A,_=execute(mut);assert np.array_equal(R[:,5:],A[:,5:]);assert np.any(R[:,4]!=A[:,4])
y=R[:,4,None];p=R[:,5:11];pr=R[:,11:];event=abs(y[:,0]-p[:,1])>=.02;L=(p-y)**2;EL=-(event[:,None]*np.log(pr)+(1-event[:,None])*np.log1p(-pr));B=(pr-event[:,None])**2
rng=np.random.default_rng(20261204);ix=rng.integers(0,4,(20000,4));groups=R[:,0];C={}
for a,b in [(3,4),(4,5),(3,5),(1,5),(2,5),(0,5)]:
    d=L[:,a]-L[:,b];g=np.array([d[groups==i].mean() for i in range(4)]);C[modes[a]+'-'+modes[b]]=[float(d.mean()),*np.quantile(g[ix].mean(1),[.025,.975]).tolist(),*g.tolist()]
S={'n':len(R),'events':int(event.sum()),'metrics':{m:[float(L[:,i].mean()),float(abs(p[:,i]-y[:,0]).mean()),float(EL[:,i].mean()),float(B[:,i].mean())] for i,m in enumerate(modes)},'contrasts':C,'residual_singular_values':diag,'mutation_changed_outcomes':int(sum(R[:,4]!=A[:,4]))}
(out/'summary.json').write_text(json.dumps(S,sort_keys=True,separators=(',',':'))+'\n');(out/'predictions.csv').write_text('fold,size,origin,dest,target,'+','.join(modes)+','+','.join('event_'+m for m in modes)+'\n'+'\n'.join(','.join(format(v,'.17g') for v in r) for r in R)+'\n')
# Dependency-free deterministic SVG; actual numerical metrics, not a schematic.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="360" viewBox="0 0 800 360"><rect width="800" height="360" fill="white"/><g font-family="sans-serif" font-size="14" fill="#222"><text x="20" y="28" font-size="19">Matched-seed contrasts: held-out performance</text>']
for j,(title,k) in enumerate([('Contrast MSE × 1000',0),('Gap-change event log loss',2)]):
    x=20+400*j;vmax=max(v[k] for v in S['metrics'].values());svg.append(f'<text x="{x}" y="55" font-weight="bold">{title}</text>')
    for i,m in enumerate(modes):
        v=S['metrics'][m][k];w=180*v/vmax;yy=78+i*42;label=v*(1000 if k==0 else 1);svg.append(f'<text x="{x}" y="{yy+14}">{m}</text><rect x="{x+110}" y="{yy}" width="{w:.2f}" height="20" fill="#356a91"/><text x="{x+115+w:.2f}" y="{yy+14}">{label:.3f}</text>')
svg.append('<text x="20" y="345" font-size="12">48 contrasts; four disjoint held-out seed pairs; lower is better. Exploratory reuse.</text></g></svg>');(out/'forecast.svg').write_text(''.join(svg)+'\n')
print(json.dumps(S,indent=2))
