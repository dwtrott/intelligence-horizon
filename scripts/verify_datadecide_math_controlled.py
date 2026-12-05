"""Independent arithmetic check of actual archived predictions and losses.
Does not re-download scores or independently optimize; checks KKT gradient.
"""
import collections,json,math,sys
import numpy as np

def check(train,test,result):
    max_error=0.0
    counts=collections.Counter(tuple(r["run"]) for r in train)
    wt=[1/(len(counts)*counts[tuple(r["run"])]) for r in train]
    def close(a,b,tol=1e-10):
        nonlocal max_error
        err=abs(a-b);max_error=max(max_error,err)
        assert err<=tol,(a,b,err)
    def sigmoid(x):
        return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
    def safe(p):return max(1e-8,min(1-1e-8,p))
    def features(r):
        h=r["history"];x=np.array([(s-r["origin"])*r["x"]/r["origin"]/10 for s in h])
        vals=np.array(r["history_values"])
        # Explicit centered covariance slope and quadratic normal equations.
        w=x-x.mean()
        v=(w@vals)/(w@w)
        mat=np.array([[sum(x**(i+j)) for j in range(3)] for i in range(3)])
        rhs=np.array([x**i@vals for i in range(3)])
        a=2*np.linalg.solve(mat,rhs)[2]
        for aa,bb in zip(v,np.array(r["controls"])[[4,8]].tolist()+r["velocity"][-3:]):
            close(float(aa),bb,1e-9)
        for aa,bb in zip(a,np.array(r["controls"])[[5,9]].tolist()+r["acceleration"][-3:]):
            close(float(aa),bb,1e-8)
        assert max(h)==r["origin"]<r["destination"]
    for r in train+test: features(r)
    for k,c in result["coefficients"].items():
        mu,sd,b=c["mean"],c["sd"],c["coef"]
        for j in range(len(mu)):
            z=[r[k][j] for r in train];m=sum(z)/len(z)
            close(m,mu[j],1e-9)
            s=math.sqrt(sum((v-m)**2 for v in z)/len(z))
            close(s or 1,sd[j],1e-8)
        def vector(r):return [1]+[(v-m)/s for v,m,s in zip(r[k],mu,sd)]
        grad=[0]+[.01*v for v in b[1:]]
        for r,w in zip(train,wt):
            z=vector(r);p=sigmoid(sum(a*c for a,c in zip(z,b)))
            for j,v in enumerate(z):grad[j]+=w*(p-r["y"])*v
        assert math.sqrt(sum(g*g for g in grad))<=1.0001e-7
        for r,p in zip(test,result["predictions"][k]):
            close(safe(sigmoid(sum(a*c for a,c in zip(vector(r),b)))),p)
    for k in ("persistence","mean","trend"):
        for r,p in zip(test,result["predictions"][k]):close(safe(r[k]),p)
    counts=collections.Counter(tuple(r["run"]) for r in test)
    wt=[1/(len(counts)*counts[tuple(r["run"])]) for r in test]
    for k,ps in result["predictions"].items():
        ll=bs=bias=0
        for r,p,w in zip(test,ps,wt):
            y=r["y"];ll-=w*(y*math.log(p)+(1-y)*math.log1p(-p))
            bs+=w*(y*(1-p)**2+(1-y)*p*p);bias+=w*(p-y)
        for a,v in [("logloss",ll),("brier",bs),("bias",bias)]:close(v,result["metrics"][k][a])
    return max_error

def main():
    d=json.load(open(sys.argv[1]));tr,te=d["train"],d["test"]
    assert len(tr)==352 and len(te)==117
    assert all(r["destination_x"]<=50 and not r["run"][0].startswith(("Falcon","FineWeb")) for r in tr)
    assert all(r["x"]>=50 and r["run"][0].startswith(("Falcon","FineWeb")) for r in te)
    assert not ({tuple(r["run"]) for r in tr}&{tuple(r["run"]) for r in te})
    errors={"main":check(tr,te,d)}
    for s,rec in d["unseen_size"].items():
        errors[s]=check([r for r in tr if r["run"][1]!=s],[te[i] for i in rec["test_indices"]],rec["result"])
    print(json.dumps({"passed":True,"maximum_absolute_discrepancies":errors,"verification":"Independent normal-equation derivatives, coefficient gradient, predictions, and metrics; not independent raw-data acquisition or optimizer."},sort_keys=True))
if __name__=="__main__":main()
