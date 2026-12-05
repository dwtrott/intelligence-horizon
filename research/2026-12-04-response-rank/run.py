import hashlib,json,sys,zipfile,itertools
from pathlib import Path
import numpy as np
src=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
D={(r['size'],r['seed'],r['step']):np.array(r['counts'])/1000 for r in json.loads(zipfile.ZipFile(src).read('panel.json'))};assert len(D)==405
steps=sorted({k[2] for k in D});sizes=[14,31,70];seeds=list(range(1,10));pairs=[(1,2),(3,4),(5,6),(7,8)];lam=.01
names=['persistence','historical','null','pca1','response1','pca2','response2','pca3','response3','full']
def rows(ss,train):
    return [(n,a,b,t,v) for n in sizes for a,b in itertools.combinations(ss,2) for t,v in zip(steps,steps[1:]) if (60000<=t and v<=100000 if train else t>=100000)]
def feat(x):return np.r_[x,x*x,[x[i]*x[j] for i in range(4) for j in range(i+1,4)]]
def data(r,dest):
    n,a,b,t,v=r;x=D[n,a,t];z=D[n,b,t];d=x-z;Z=np.stack([d,x*x-z*z,d*np.log(n),d*np.log(t),d*np.log(v-t)],axis=1);X=feat(x)-feat(z);y=dest[n,a,v]-dest[n,b,v];h=np.mean([D[n,a,s]-D[n,b,s] for s in [s for s in steps if s<=t][-5:]],axis=0);return Z,X,y,d,h
def fit(ss,dest):
    Z,X,Y,_,_=map(np.array,zip(*(data(r,dest) for r in rows(ss,True))));zs=np.sqrt(np.mean(Z*Z,axis=0));xs=np.sqrt(np.mean(X*X,axis=0));assert min(zs.ravel())>0 and min(xs)>0;Z=Z/zs;X=X/xs
    c=np.array([np.linalg.solve(Z[:,j].T@Z[:,j]/len(X)+lam*np.eye(5),Z[:,j].T@Y[:,j]/len(X)) for j in range(4)])
    R=Y-np.sum(Z*c,axis=2);G=X.T@X/len(X)+lam*np.eye(X.shape[1]);K=X.T@R/len(X);e,U=np.linalg.eigh(G);inv=(U/np.sqrt(e))@U.T;T=inv@K;_,s,V=np.linalg.svd(T,full_matrices=False);_,_,P=np.linalg.svd(X,full_matrices=False);W=[]
    for r in [1,2,3]:
        Q=P[:r].T;W.append(Q@np.linalg.solve(Q.T@G@Q,Q.T@K));W.append(inv@T@V[:r].T@V[:r])
    W.append(np.linalg.solve(G,K));return zs,xs,c,np.array(W),s

def pred(r,m,dest):
    Z,X,_,d,h=data(r,dest);zs,xs,c,W,_=m;p=np.sum(Z/zs*c,axis=1);return np.clip(np.vstack([d,h,p,p+(X/xs)@W]),-1,1)
def execute(dest):
    rec=[];spectra=[]
    for j,pair in enumerate(pairs):
        tr=[s for s in seeds if s not in pair];m=fit(tr,dest);spectra.append(m[-1].tolist());res=[]
        for inner in pairs:
            if inner==pair:continue
            fm=fit([s for s in tr if s not in inner],dest)
            for r in rows(inner,True):res.append(data(r,dest)[2]-pred(r,fm,dest))
        res=np.array(res);res=np.concatenate([res,-res]);assert len(res)==72
        for r in rows(pair,False):
            p=pred(r,m,dest);n,a,b,t,v=r;y=data(r,dest)[2];pr=(1+np.sum(abs(np.clip(p+res,-1,1)-p[0])>=.02,axis=0))/(len(res)+2)
            rec.append((j,n,t,v,y,p,pr))
    return rec,spectra
R,S=execute(D);assert len(R)==48
mut={k:1-v if k[2]>100000 else v for k,v in D.items()};A,_=execute(mut);assert all(np.array_equal(x[5],y[5]) and np.array_equal(x[6],y[6]) for x,y in zip(R,A))
y=np.array([r[4] for r in R]);p=np.array([r[5] for r in R]);pr=np.array([r[6] for r in R]);event=abs(y-p[:,0])>=.02;L=(p-y[:,None,:])**2;EL=-(event[:,None,:]*np.log(pr)+(1-event[:,None,:])*np.log1p(-pr));B=(pr-event[:,None,:])**2
groups=np.array([r[0] for r in R]);ix=np.random.default_rng(20261204).integers(0,4,(20000,4));C={}
for a,b in [(3,4),(5,6),(7,8),(2,4),(0,4),(1,4),(9,4),(2,9)]:
    d=L[:,a]-L[:,b];g=np.array([d[groups==i].mean() for i in range(4)]);C[names[a]+'-'+names[b]]=[float(d.mean()),*np.quantile(g[ix].mean(1),[.025,.975]).tolist(),*g.tolist()]
result={'n_vectors':len(R),'n_coordinates':int(y.size),'events':int(event.sum()),'metrics':{m:[float(L[:,i].mean()),float(EL[:,i].mean()),float(B[:,i].mean()),*L[:,i].mean(0).tolist()] for i,m in enumerate(names)},'contrasts':C,'response_singular_values':S,'mutation_changed_coordinates':int(np.sum(y!=np.array([r[4] for r in A])))}
(out/'summary.json').write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
(out/'predictions.csv').write_text('fold,size,origin,dest,coordinate,target,'+','.join(names)+','+','.join('event_'+m for m in names)+'\n'+'\n'.join(','.join(format(v,'.17g') for v in [*r[:4],j,r[4][j],*r[5][:,j],*r[6][:,j]]) for r in R for j in range(4))+'\n')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420"><rect width="800" height="420" fill="white"/><g font-family="sans-serif" font-size="13" fill="#222"><text x="20" y="25" font-size="18">Response-rank forecast bottleneck — held-out contrasts</text>']
for j,(title,k) in enumerate([('MSE × 1000',0),('Gap-change event log loss',1)]):
    x=20+400*j;mx=max(v[k] for v in result['metrics'].values());svg.append(f'<text x="{x}" y="48" font-weight="bold">{title}</text>')
    for i,m in enumerate(names):
        v=result['metrics'][m][k];w=210*v/mx;yy=60+i*32;svg.append(f'<text x="{x}" y="{yy+14}">{m}</text><rect x="{x+80}" y="{yy}" width="{w:.3f}" height="19" fill="{"#36789b" if "response" in m else "#999999"}"/><text x="{x+85+w:.3f}" y="{yy+14}">{v*(1000 if k==0 else 1):.4f}</text>')
svg.append('<text x="20" y="403" font-size="12">48 vectors, 192 coordinates; four pair groups; exploratory reuse; lower is better.</text></g></svg>');(out/'forecast.svg').write_text(''.join(svg)+'\n')
print(json.dumps(result,indent=2))
