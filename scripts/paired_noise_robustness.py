"""Run: python paired_noise_robustness.py one-shot-math-transfer.zip crystal_geometry_audit.json output.json"""
import sys, json, zipfile, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.special import expit, logit

def main(panel_zip, geometry, output):
    with zipfile.ZipFile(panel_zip) as z:
        panel=json.loads(z.read('one_shot_panel.json'))
        archived=json.loads(z.read('one_shot_results.json'))['results']
    rows=[]; mats={}; prec={}
    for d in panel:
        s=np.array(d['steps']); a=np.array(d['target']); b=np.array(d['precursor']); rid=d['run']; prec[rid]=b
        for j in range(4,len(s)-2):
            assert s[j+2]==s[j]+40
            t=(s[j-4:j+1]-s[j])/20
            P=np.linalg.pinv(np.c_[np.ones(5),t,t*t/2]); A=a[j-4:j+1]; B=b[j-4:j+1]
            x=np.r_[np.log1p(s[j]/20),A[-1],A.mean(),(P@A)[1:],B[-1],B.mean(),(P@B)[1:]]
            rows.append(dict(run=rid,group=d['group'],origin=int(s[j]),destination=int(s[j+2]),anchor=A.mean(),x=x,y=a[j+2]))
            M=np.zeros((9,len(s))); M[5,j]=1; M[6,j-4:j+1]=.2; M[7:,j-4:j+1]=P[1:]; mats[rid,int(s[j])]=M
    train=[r for r in rows if r['destination']<=240 and r['group']!='base7B']; test=[r for r in rows if r['origin']>=240 and r['group']=='base7B']; assert (len(train),len(test))==(56,124)
    def weights(rs):
        ids=[r['run'] for r in rs]; w=np.array([1/ids.count(i) for i in ids]); return w/w.sum()
    w=weights(test); y=np.array([r['y'] for r in test]); ids=sorted({r['run'] for r in test}); slices={}; offset=0
    for rid in ids:
        slices[rid]=slice(offset,offset+len(prec[rid])); offset+=len(prec[rid])
    b=np.concatenate([prec[r] for r in ids]); M=np.zeros((len(test),9,len(b)))
    for i,r in enumerate(test): M[i,:,slices[r['run']]]=mats[r['run'],r['origin']]
    def fit(tr,n):
        X=np.array([r['x'][:n] for r in tr]); Z=np.array([r['x'][:n] for r in test]); mu=X.mean(0); sd=X.std(0); sd[sd<1e-12]=1
        X=np.c_[np.ones(len(X)),(X-mu)/sd]; Z=np.c_[np.ones(len(Z)),(Z-mu)/sd]
        o=logit([r['anchor'] for r in tr]); ot=logit([r['anchor'] for r in test]); wt=weights(tr); yt=np.array([r['y'] for r in tr]); pen=np.r_[.01,np.repeat(.1,n)]
        def obj(v):
            a=o+X@v; return wt@(np.logaddexp(0,a)-yt*a)+.5*np.dot(pen,v*v)
        def jac(v): return X.T@(wt*(expit(o+X@v)-yt))+pen*v
        def hess(v):
            p=expit(o+X@v); return X.T@((wt*p*(1-p))[:,None]*X)+np.diag(pen)
        res=minimize(obj,np.zeros(n+1),jac=jac,hess=hess,method='trust-exact',options={'gtol':1e-10}); assert np.linalg.norm(jac(res.x))<1e-7
        return ot+Z@res.x, np.einsum('ijk,j->ik',M[:,:n,:],res.x[1:]/sd)
    def ll(a): return np.logaddexp(0,a)-y*a
    def metrics(a):
        p=expit(a);return dict(logloss=float(w@ll(a)),brier=float(w@(p*p-2*p*y+y)),bias=float(w@(p-y)))
    out={'scope':'retrospective hypothetical shared precursor error; not prospective validation','input_sha256':[hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [panel_zip,geometry]],'cohorts':{},'geometry':{}}
    rng=np.random.default_rng(2718); max_grad=max_pred=0.; checks=0
    for name,tr in [('small_to_7B',train),('base_only_to_7B',[r for r in train if r['group']=='base1.5B'])]:
        fits={k:fit(tr,n) for k,n in [('static',7),('velocity',8),('acceleration',9)]}; old=archived[name]['predictions']; assert len(old)==len(test)
        for k,(a,J) in fits.items():
            assert all((r['run'],r['origin'],r['y'])==(q['run'],q['origin'],q['y']) for r,q in zip(test,old))
            max_pred=max(max_pred,float(np.max(np.abs(expit(a)-[r['predictions'][k] for r in old]))))
        assert max_pred<1e-6
        ans={}
        for k,l in [('static','velocity'),('velocity','acceleration')]:
            a,A=fits[k]; c,C=fits[l]
            def f(d): return float(w@(ll(a+A@d)-ll(c+C@d)))
            zero=np.zeros(len(b)); nominal=f(zero); g=(w*(expit(a)-y))@A-(w*(expit(c)-y))@C
            per=np.array([np.mean((ll(a)-ll(c))[[r['run']==rid for r in test]]) for rid in ids]); boot=per[np.array(list(itertools.product(range(len(ids)),repeat=len(ids))))].mean(1)
            for j in range(len(b)):
                d=zero.copy(); d[j]=1e-5; max_grad=max(max_grad,abs((f(d)-f(-d))/2e-5-g[j]))
            assert max_grad<1e-8
            cases={}
            for count in [1,5,10]:
                eps=count/500; lo=np.maximum(-eps,-b); hi=np.minimum(eps,1-b)
                dl=np.where(g>=0,lo,hi); dh=np.where(g>=0,hi,lo)
                rad=np.maximum(-lo,hi); rem=float(w@((np.abs(A)@rad)**2+(np.abs(C)@rad)**2)/8)
                bound=[float(nominal+g@dl-rem),float(nominal+g@dh+rem)]
                vals=[]
                for d in [dl,dh]:
                    vals.append(dict(contrast=f(d),models={k:metrics(a+A@d),l:metrics(c+C@d)},delta_nonzero=int(np.count_nonzero(d))))
                for d in [dl,dh]+[rng.uniform(lo,hi) for _ in range(100)]:
                    v=f(d); assert bound[0]-1e-12<=v<=bound[1]+1e-12; checks+=1
                cases[str(count)]=dict(bound=bound,witnesses=vals,remainder=rem)
            ans[k+'-'+l]=dict(nominal=nominal,bootstrap=np.quantile(boot,[.025,.975]).tolist(),scenarios=cases)
        out['cohorts'][name]=ans
    out['verification']=dict(max_prediction_gap=max_pred,max_gradient_gap=max_grad,feasible_bound_checks=checks)
    geo=json.loads(Path(geometry).read_text())['records']; gap=0.; moment=0.; dual_bound=0.
    for split,rs in geo.items():
        rr=[]
        for r in rs:
            t=(np.array(r['history'])-r['origin'])/3000; h=r['h']; X=np.array([np.ones(5),t,t*t/2]); z=np.array([0,h,h*h/2]); ls=z@np.linalg.pinv(X.T)
            p=linprog(np.ones(10),A_eq=np.c_[X,-X],b_eq=z,bounds=(0,None),method='highs')
            d=linprog(-z,A_ub=np.r_[X.T,-X.T],b_ub=np.ones(10),bounds=[(None,None)]*3,method='highs'); assert p.success and d.success
            v=p.x[:5]-p.x[5:]; dual=-d.fun; gap=max(gap,abs(p.fun-dual)); moment=max(moment,float(np.max(np.abs(X@v-z)))); dual_bound=max(dual_bound,float(np.max(np.abs(X.T@d.x))-1))
            assert abs(np.abs(ls).sum()-r['increment']['l1'])<1e-9 and p.fun<=np.abs(ls).sum()+1e-9
            rr.append(dict(origin=r['origin'],destination=r['destination'],least_squares=float(np.abs(ls).sum()),minimax=float(p.fun),dual=dual,weights=v.tolist(),dual_polynomial=d.x.tolist()))
        out['geometry'][split]=dict(n=len(rr),least_squares_range=[min(r['least_squares'] for r in rr),max(r['least_squares'] for r in rr)],minimax_range=[min(r['minimax'] for r in rr),max(r['minimax'] for r in rr)],records=rr)
    assert max(gap,moment,dual_bound)<1e-8; out['geometry_verification']=dict(max_duality_gap=gap,max_moment_error=moment,max_dual_violation=dual_bound)
    Path(output).write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
