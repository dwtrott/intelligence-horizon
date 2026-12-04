# Usage: python run.py authenticated.zip prior.py prior.json output_dir
import sys,json
from pathlib import Path
z,prev,ps,out=sys.argv[1:];sys.argv=[sys.argv[0],z,out]
exec(Path(prev).read_text().split('records={}; selections=[]')[0])
from scipy.optimize import root
from itertools import product
models=['persistence','historical',*names]; prior=json.loads(Path(ps).read_text()); rows=[]; events=[]; weights=[]
def forecast(ss,o,end,f,mode):
    R={}
    if mode in names:
        for n,s,v,x,y in rollout(f,ss,o,end,mode): R[n,s,v-o]=(float(x[0]),float(y[0]),float(D[n,s,o][0]))
    else:
        for n,s,v in product(sizes,ss,[t for t in steps if o<t<=end]):
            x=D[n,s,o][0]; p=x if mode=='persistence' else np.mean([D[n,s,t][0] for t in steps if t<=o][-5:]);R[n,s,v-o]=(float(p),float(D[n,s,v][0]),float(x))
    return R
def mix(R,mode,w,k):return sum(a*R[m][k][0] for a,m in zip(w,['persistence','historical',mode]))
for fold in prior['selection']:
    test=fold['test'];tr=[s for s in seeds if s not in test];cal={};outer={}
    for m in models:
        pen=fold['selection'][m]['penalty'] if m in names else None;cal[m]={}
        for val in [tr[::2],tr[1::2]]:
            f=train([s for s in tr if s not in val],70000,m,pen) if m in names else None;cal[m].update(forecast(val,70000,100000,f,m))
        f=train(tr,100000,m,pen) if m in names else None;outer[m]=forecast(test,100000,143000,f,m)
    keys=sorted(cal['persistence']); W={}
    for m in names:
        grid=[(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)]
        W[m]=min(grid,key=lambda w:(np.mean([ll(cal[m][k][1],mix(cal,m,w,k)) for k in keys]),w[2],w[1]));weights.append(dict(test=test,mode=m,w=W[m]))
    for k in sorted(outer['persistence']):
        n,s,h=k;_,y,x=outer['persistence'][k];p={m:outer[m][k][0] for m in models};p.update({m+'_mix':mix(outer,m,W[m],k) for m in names});rows.append(dict(size=n,seed=s,h=h,y=y,p=p))
        if h not in (10000,20000,30000):continue
        r={}
        for m,q in p.items():
            base=m.removesuffix('_mix');res=[cal[base][a][1]-(mix(cal,base,W[base],a) if m.endswith('_mix') else cal[base][a][0]) for a in keys if a[2]==h];assert len(res)==18
            r[m]=(sum(q-x+d>=.02-1e-12 for d in res)+.5)/19
        events.append(dict(size=n,seed=s,h=h,y=int(round(1000*(y-x))>=20),p=r))
assert len(rows)==108 and len(events)==81
ix=np.random.default_rng(20261204).integers(0,9,(20000,9))
def evaluate(R):
    Y=np.array([r['y'] for r in R]);S=np.array([r['seed'] for r in R]);metrics={};L={}
    for m in R[0]['p']:
        p=np.array([r['p'][m] for r in R]);L[m]=ll(Y,p);metrics[m]=[float(L[m].mean()),float(np.mean(Y*(1-p)**2+(1-Y)*p*p))]
    contrasts={}
    for a,b in [('persistence','interactions_mix'),('historical','interactions_mix'),('null_mix','interactions_mix'),('additive_mix','interactions_mix'),('interactions','interactions_mix')]:
        d=L[a]-L[b];v=np.array([d[S==s].mean() for s in seeds]);contrasts[a+'-'+b]=[float(d.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist(),int(sum(v>0))]
    return dict(metrics=metrics,contrasts=contrasts)
branches=[]
for alpha in [.1,.6]:
    b=alpha-1/3
    for d in np.geomspace(1e-6,1e-2,25):
        mu=-np.sign(b)*d; a=np.sqrt(-mu/b)
        def F(v):
            x,y=v;return np.tanh([(1+mu)*x+alpha*x*y,.5*y+.5*x*x])
        r=root(lambda v:(F([a*v[0],a*a*v[1]])-np.array([a*v[0],a*a*v[1]]))/np.array([a*d,a*a]),[1,1],tol=1e-9);x,y=r.x*np.array([a,a*a]);err=float(np.linalg.norm(F([x,y])-[x,y]));assert x>0 and err<1e-12
        q=F([x,y]);J=np.diag(1-q*q)@np.array([[1+mu+alpha*y,alpha*x],[x,.5]]);rho=float(max(abs(np.linalg.eigvals(J))));branches.append(dict(alpha=alpha,mu=float(mu),x=float(x),y=float(y),approx=float(a),radius=rho,residual=err));assert (rho<1)==(b<0)
summary=dict(n=len(rows),events=len(events),event_count=sum(r['y'] for r in events),weights=weights,accuracy=evaluate(rows),gain=evaluate(events),branch_max_residual=max(r['residual'] for r in branches),threshold_crossings=sum(r['y']>=.75 for r in rows))
for n,o in [('summary',summary),('predictions',rows),('events',events),('branches',branches)]: (Path(out)/(n+'.json')).write_text(json.dumps(o,sort_keys=True,indent=2)+'\n')
plt.rcParams['svg.hashsalt']='ih-slaving';fig,ax=plt.subplots(1,2,figsize=(11,4));
for alpha in [.1,.6]:
    R=[r for r in branches if r['alpha']==alpha];ax[0].plot([r['mu'] for r in R],[r['x'] for r in R],'.-',label=f'alpha={alpha}');ax[0].plot([r['mu'] for r in R],[r['approx'] for r in R],'--',color=ax[0].lines[-1].get_color())
ax[0].axvline(0,color='gray',ls=':');ax[0].set(xlabel='Critical parameter mu',ylabel='Positive branch x',title='Synthetic: stable vs unstable branch');ax[0].legend();M=summary['accuracy']['metrics'];ax[1].barh(list(M),[1000*(v[0]-M['persistence'][0]) for v in M.values()]);ax[1].set(xlabel='Excess log loss vs persistence x 1000',title='Real data: held-out mixtures');fig.tight_layout();fig.savefig(Path(out)/'results.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(summary,sort_keys=True))
