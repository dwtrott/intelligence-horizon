import sys, json, hashlib, zipfile, itertools
from pathlib import Path
import numpy as np
src,out=Path(sys.argv[1]),Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d980e7eca856509c8b216655fd264ac8d28eccbdc7575d090092a5c9ec390060'
D={(r['size'],r['seed'],r['step']):np.array(r['counts'],dtype=int) for r in json.loads(zipfile.ZipFile(src).read('panel.json'))};assert len(D)==405
sizes=[14,31,70];seeds=list(range(1,10));pairs=[(1,2),(3,4),(5,6),(7,8)];steps=sorted({k[2] for k in D});hs=[10000,20000,30000];names=['persistence','historical','null','additive','interaction'];lam=.01

def rows(ss,train):
    return [(n,a,b,t,t+h) for n in sizes for a,b in itertools.combinations(ss,2) for t in ([60000,70000,80000,90000] if train else [100000]) for h in hs if not train or t+h<=100000]
def feat(x,j,n,t,h):
    v=x[j];z=[v,v*v,v**3,v*np.log(n),v*np.log(t),v*h,v*v*h]
    a=[q for i,w in enumerate(x) if i!=j for q in (w,w*w,w*h)]
    return np.array(z+a+[x[i]*x[k] for i,k in itertools.combinations(range(4),2)])
def datum(r,dest):
    n,a,b,t,u=r;x=D[n,a,t]/1000;z=D[n,b,t]/1000;X=np.stack([feat(x,j,n,t,(u-t)/10000)-feat(z,j,n,t,(u-t)/10000) for j in range(4)])
    y=dest[n,a,u]-dest[n,b,u];d=D[n,a,t]-D[n,b,t];h=np.mean([D[n,a,s]-D[n,b,s] for s in [s for s in steps if s<=t][-5:]],axis=0)/1000
    return X,y,d,h

def fit(ss,dest):
    X,Y,_,_=map(np.array,zip(*(datum(r,dest) for r in rows(ss,True))));Y=Y/1000;sc=np.sqrt(np.mean(X*X,axis=0));assert np.all(sc>0);X=X/sc;models=[]
    for k in (7,16,22):
        W=np.array([np.linalg.solve(X[:,j,:k].T@X[:,j,:k]/len(X)+lam*np.eye(k), X[:,j,:k].T@Y[:,j]/len(X)) for j in range(4)])
        models.append(W)
    return sc,models

def pred(r,m,dest):
    X,_,d,h=datum(r,dest);sc,models=m;X=X/sc
    return np.clip(np.array([d/1000,h,*[np.sum(X[:,:w.shape[1]]*w,axis=1) for w in models]]),-1,1)
def execute(dest):
    rec=[]
    for g,pair in enumerate(pairs):
        tr=[s for s in seeds if s not in pair];m=fit(tr,dest);res=[]
        for inner in pairs:
            if inner==pair:continue
            fm=fit([s for s in tr if s not in inner],dest)
            for r in rows(inner,True):res.append(datum(r,dest)[1]/1000-pred(r,fm,dest))
        res=np.array(res);res=np.concatenate([res,-res]);assert len(res)==162
        for r in rows(pair,False):
            p=pred(r,m,dest);_,y,d,_=datum(r,dest);pr=(1+np.sum(abs(np.clip(p+res,-1,1)-d/1000)>=.02,axis=0))/(len(res)+2)
            rec.append((g,*r,y,d,p,pr))
    return rec
R=execute(D);assert len(R)==36
A=execute({k:1000-v if k[2]>100000 else v for k,v in D.items()});assert all(np.array_equal(x[-2],y[-2]) and np.array_equal(x[-1],y[-1]) for x,y in zip(R,A))
y=np.array([r[-4] for r in R]);d=np.array([r[-3] for r in R]);p=np.array([r[-2] for r in R]);pr=np.array([r[-1] for r in R]);event=abs(y-d)>=20;L=(p-y[:,None,:]/1000)**2;EL=-(event[:,None,:]*np.log(pr)+(1-event[:,None,:])*np.log1p(-pr));B=(pr-event[:,None,:])**2
groups=np.array([r[0] for r in R]);ix=np.random.default_rng(20261204).integers(0,4,(20000,4));contrasts={}
for a,b in [(2,3),(3,4),(2,4),(0,4),(1,4)]:
    vals={}
    for nm,loss in [('mse',L),('event_log_loss',EL)]:
        diff=loss[:,a]-loss[:,b];g=np.array([diff[groups==i].mean() for i in range(4)]);vals[nm]=[float(diff.mean()),*np.quantile(g[ix].mean(1),[.025,.975]).tolist(),*g.tolist()]
    contrasts[names[a]+'-'+names[b]]=vals
# A directed chain vs directed three-cycle with equal magnitudes per active edge.
# J=-diag(damping)+k A; bounded map c'=sigmoid(W(c-.5)) - c, W=4(J+I).
# With damping <=1 this also has nonnegative self weights. Retain node 0, eliminate nodes 1,2.
damp=np.array([.6,.8,1.]);D0=np.diag(damp);cycle=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]);chain=cycle.copy();chain[0,2]=0;kc=float(np.prod(damp)**(1/3));sweep=[]
for k in np.linspace(0,1.4,141):
    J=-D0+k*cycle;F=-D0+k*chain;H=J[1:,1:];schur=float(J[0,0]-J[0,1:]@np.linalg.solve(H,J[1:,0]));alpha=float(max(np.linalg.eigvals(J).real));af=float(max(np.linalg.eigvals(F).real));assert abs(schur-(-damp[0]+k**3/(damp[1]*damp[2])))<1e-12;assert np.sign(alpha)==np.sign(schur)
    W=4*(J+np.eye(3));eps=1e-6
    def f(c):return 1/(1+np.exp(-W@(c-.5)))-c
    fd=np.stack([(f(.5+eps*v)-f(.5-eps*v))/(2*eps) for v in np.eye(3)],axis=1);sweep.append([float(k),alpha,af,schur,float(np.max(abs(J-fd)))])
Jc=-D0+kc*cycle;assert min(abs(np.linalg.eigvals(Jc)))<1e-12
summary={'vectors':len(R),'coordinates':int(y.size),'events':int(event.sum()),'fit_rows':len(rows(seeds[2:],True)),'calibration_residual_vectors':162,'metrics':{m:[float(L[:,i].mean()),float(EL[:,i].mean()),float(B[:,i].mean())] for i,m in enumerate(names)},'contrasts':contrasts,'mutation_changed':int(np.sum(y!=np.array([r[-4] for r in A]))),'critical_gain':kc,'max_fd_error':max(r[-1] for r in sweep),'sweep':sweep}
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,separators=(',',':'))+'\n')
(out/'predictions.csv').write_text('fold,size,seed_a,seed_b,origin,dest,coordinate,target,origin_contrast,'+','.join(names)+','+','.join('event_'+m for m in names)+'\n'+'\n'.join(','.join(format(v,'.17g') for v in [*r[:6],j,r[-4][j]/1000,r[-3][j]/1000,*r[-2][:,j],*r[-1][:,j]]) for r in R for j in range(4))+'\n')
# Small actual SVG based on computed arrays, plot signed spectral abscissa and forecast MSE.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="340" viewBox="0 0 860 340"><rect width="860" height="340" fill="white"/><g font-family="sans-serif" font-size="12" fill="#222"><text x="20" y="25" font-size="17">Cooperative loop threshold and fixed-origin forecasting</text>']
for v in [-.6,-.3,0,.3,.6]:
    yy=165-150*v;svg.append(f'<path d="M50 {yy} H410" stroke="#ddd"/><text x="15" y="{yy+4}">{v:g}</text>')
for j,col in [(1,'#0072b2'),(2,'#999999'),(3,'#d55e00')]:
    # Schur values above plot range are clipped by SVG clipPath.
    pts=' '.join(f'{50+360*r[0]/1.4:.2f},{165-150*r[j]:.2f}' for r in sweep);svg.append(f'<polyline clip-path="url(#p)" points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
svg.append(f'<defs><clipPath id="p"><rect x="50" y="50" width="360" height="215"/></clipPath></defs><path d="M{50+360*kc/1.4:.2f} 50 V265" stroke="#777" stroke-dasharray="4 3"/><text x="50" y="45">Spectral abscissa / Schur correction</text><text x="50" y="282">0</text><text x="400" y="282">1.4</text><text x="180" y="300">Coupling gain k</text><text x="50" y="320" fill="#0072b2">Cycle</text><text x="105" y="320" fill="#999">Chain</text><text x="165" y="320" fill="#d55e00">Schur</text>')
mx=max(v[0] for v in summary['metrics'].values());svg.append('<text x="450" y="45">Held-out MSE × 1000 (lower is better)</text>')
for i,m in enumerate(names):
    v=summary['metrics'][m][0];w=240*v/mx;yy=65+42*i;svg.append(f'<text x="450" y="{yy+15}">{m}</text><rect x="540" y="{yy}" width="{w:.2f}" height="22" fill="#0072b2"/><text x="{545+w:.2f}" y="{yy+15}">{v*1000:.3f}</text>')
svg.append('<text x="450" y="300">36 vectors; 4 seed-pair groups; exploratory reuse.</text></g></svg>');(out/'results.svg').write_text(''.join(svg)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='sweep'},indent=2))
