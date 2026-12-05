# Usage: python response.py authenticated.zip prior_run.py prior_summary.json prior_predictions.json output_dir
import sys,json
from pathlib import Path
args=sys.argv[1:]; assert len(args)==5
z,prev,ps,pp,out=args; sys.argv=[sys.argv[0],z,out]
exec(Path(prev).read_text().split('records={}; selections=[]')[0])
prior=json.loads(Path(ps).read_text()); old={(r['size'],r['seed'],r['dest']):r for r in json.loads(Path(pp).read_text())}
models=['historical','persistence',*names]; rows=[]; sens=[]; err=0.; reproduce=0.
def step(fits,n,t,v,x,mode):
    w=-np.expm1(-(v-t)/10000); ys=[]; J=[]
    for j,(mu,sd,b) in enumerate(fits):
        a=np.array([np.log(n),np.log(t),x[j]]); da=np.zeros((3,4));da[2,j]=1
        df=[*da,*[da[i]*a[k]+a[i]*da[k] for i in range(3) for k in range(i,3)]]; eye=np.eye(4)
        if mode!='null':df.extend([eye[k] for k in range(4) if k!=j]+[2*x[k]*eye[k] for k in range(4) if k!=j])
        if mode=='interactions':df.extend([eye[k]*x[l]+x[k]*eye[l] for k in range(4) for l in range(k+1,4)])
        e=expit(np.r_[1,(feat(n,t,x,j,mode)-mu)/sd]@b);ys.append((1-w)*x[j]+w*e);J.append((1-w)*eye[j]+w*e*(1-e)*(b[1:]/sd)@np.array(df))
    return np.array(ys),np.array(J)
def free(fits,n,origin,x,mode,end):
    t=origin; M=np.eye(4); res=[]
    for v in steps:
        if origin<v<=end:
            x,J=step(fits,n,t,v,x,mode);M=J@M;res.append((v,x,M.copy(),J));t=v
    return res
def forecast(ss,origin,end,fits,mode):
    R={}
    for n in sizes:
        for s in ss:
            x=D[n,s,origin];hist=np.mean([D[n,s,t] for t in steps if t<=origin][-5:],axis=0)
            if mode in names: vals=[(v,p) for v,p,_,_ in free(fits,n,origin,x,mode,end)]
            else:vals=[(v,x if mode=='persistence' else hist) for v in steps if origin<v<=end]
            for v,p in vals:R[n,s,v-origin]=(float(p[0]),float(D[n,s,v][0]),float(x[0]))
    return R
for fold in prior['selection']:
    test=fold['test'];tr=[s for s in seeds if s not in test];inner=[tr[::2],tr[1::2]];cal={};testpred={}
    for mode in models:
        pen=fold['selection'][mode]['penalty'] if mode in names else None;cal[mode]={}
        for val in inner:
            f=train([s for s in tr if s not in val],70000,mode,pen) if mode in names else None
            cal[mode].update(forecast(val,70000,100000,f,mode))
        f=train(tr,100000,mode,pen) if mode in names else None
        testpred[mode]=forecast(test,100000,143000,f,mode)
        if mode not in names:continue
        for n in sizes:
            for s in test:
                x=D[n,s,100000];R=free(f,n,100000,x,mode,143000);h=1e-6
                plus=[free(f,n,100000,x+h*np.eye(4)[j],mode,143000) for j in range(4)];minus=[free(f,n,100000,x-h*np.eye(4)[j],mode,143000) for j in range(4)]
                for i,(v,p,M,J) in enumerate(R):
                    fd=np.column_stack([(plus[j][i][1]-minus[j][i][1])/(2*h) for j in range(4)]);err=max(err,float(np.max(abs(fd-M))));reproduce=max(reproduce,float(np.max(abs(p-old[n,s,v]['pred'][mode]))))
                    sens.append(dict(mode=mode,size=n,seed=s,dest=v,product_norm=float(np.linalg.norm(M,2)),step_radius=float(max(abs(np.linalg.eigvals(J)))),target_cross=float(np.linalg.norm(M[0,1:])),product=M.tolist()))
    for (n,s,h),(p,y,x) in testpred['persistence'].items():
        if h not in (10000,20000,30000):continue
        event=int(round(1000*(y-x))>=20);r=dict(size=n,seed=s,h=h,event=event,prob={})
        for mode in models:
            q,_,_=testpred[mode][n,s,h]; cr=[(a,b,c) for (nn,ss,hh),(a,b,c) in cal[mode].items() if hh==h]; assert len(cr)==18
            r['prob'][mode]=(sum(q-x+b-a>=.02-1e-12 for a,b,c in cr)+.5)/(len(cr)+1)
        r['prob']['prevalence']=(sum(round(1000*(b-c))>=20 for a,b,c in cr)+.5)/(len(cr)+1);rows.append(r)
assert err<1e-7 and reproduce<1e-8 and len(rows)==81 and len(sens)==324
ix=np.random.default_rng(20261204).integers(0,9,(20000,9));S=np.array([r['seed'] for r in rows]);Y=np.array([r['event'] for r in rows]);metrics={};loss={}
for mode in [*models,'prevalence']:
    p=np.array([r['prob'][mode] for r in rows]);L=ll(Y,p);loss[mode]=L;metrics[mode]=dict(logloss=float(L.mean()),brier=float(np.mean((Y-p)**2)),bias=float(np.mean(p-Y)))
def interval(values,labels):
    m=np.array([np.mean(values[labels==s]) for s in seeds]);return [float(m.mean()),*np.quantile(m[ix].mean(1),[.025,.975]).tolist(),int(sum(m>0))]
contrasts={a+'-'+b:interval(loss[a]-loss[b],S) for a,b in [('historical','interactions'),('persistence','interactions'),('prevalence','interactions'),('null','interactions'),('additive','interactions')]}
stability={}
for mode in names:
    r=[r for r in sens if r['mode']==mode];final=[a for a in r if a['dest']==143000];stability[mode]=dict(max_product=max(a['product_norm'] for a in r),expansive_products=sum(a['product_norm']>1 for a in r),max_step_radius=max(a['step_radius'] for a in r),final_target_cross=interval(np.array([a['target_cross'] for a in final]),np.array([a['seed'] for a in final])))
result=dict(n=len(rows),events=int(Y.sum()),events_by_horizon={str(h):sum(r['event'] for r in rows if r['h']==h) for h in (10000,20000,30000)},metrics=metrics,contrasts=contrasts,stability=stability,fd_error=err,prior_prediction_error=reproduce)
for name,obj in [('summary',result),('events',rows),('sensitivities',sens)]: (Path(out)/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
plt.rcParams['svg.hashsalt']='ih-response';fig,ax=plt.subplots(1,2,figsize=(10,4));
for mode in names:
    rr=[r for r in sens if r['mode']==mode];vv=sorted({r['dest'] for r in rr});ax[0].plot(vv,[max(r['product_norm'] for r in rr if r['dest']==v) for v in vv],'o-',label=mode)
ax[0].axhline(1,ls='--',color='gray');ax[0].set(xlabel='Destination step',ylabel='Maximum product singular value',title='Fitted map finite-time response');ax[0].legend();ax[1].barh(list(metrics),[v['logloss'] for v in metrics.values()]);ax[1].set(xlabel='Event log loss (lower better)',title='Held-out gain >= 2 percentage points');fig.tight_layout();fig.savefig(Path(out)/'response.svg',metadata={'Date':None});plt.close(fig)
print(json.dumps(result,indent=2))
