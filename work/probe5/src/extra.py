"""Exploratory robustness tests. Learn relative change rates and feedback scatter from allowed data."""
import copy
import numpy as np
from active import ROOT,sense,pack
from experiment import *
from belief import NY

def broaden(model,tr,scale):
    # Generate a second feedback model using only the training distribution.
    broad=copy.deepcopy(model)
    i=np.tile(np.arange(len(tr)),48)
    v=sense(tr[i][:,[3,4,5,9,10]],np.random.default_rng(4444))
    m,s,p=pack(v,model.bounds,1).T
    y=(tr[i][:,[6,8]]/scale).mean(1)
    var=np.array([y[m==j].var() for j in range(4)])
    rng=np.random.default_rng(123)
    z=y[:,None]+rng.normal(0,.90,(len(y),32))
    bins=(z[:,:,None]>=model.edge[m,None,:]).sum(2)
    for j in range(36):
        k=j if j<4 else (j-4)//8
        ok=m==k
        if j>=4:
            ok=ok&(p==(j-4)%8)
        counts=np.bincount((s[ok,None]*NY+bins[ok]).ravel(),minlength=8*NY).reshape(8,NY)/32
        marginal=(counts.sum(0)+.5)/(counts.sum()+NY*.5)
        wrong=model.prob[0,k,:,None]*marginal
        correct=(counts+8*wrong)/(counts.sum()+8)
        broad.broken[j]=wrong
        broad.healthy[j]=.95*correct+.05*wrong
    broad.lr=np.divide(broad.healthy,broad.broken,out=np.ones_like(broad.broken),where=broad.broken>0)
    return broad,var

def run_extra(model,wide,var,policies,d,scene,sigma):
    x,_=observation(d,scene)
    reports=d['y']+sigma*d['noise']
    methods=['base','noise_monitor','learn_rate','both']
    rates=np.array([1/3072,H0,1/192,1/32])
    plans=np.array(policies)
    lr=np.stack([model.lr,wide.lr])
    # Four independent controllers, same comparisons and potential outcomes.
    r=x.shape[1]
    n=r*4
    ix=np.tile(np.arange(r),4)
    who=np.repeat(np.arange(4),r)
    multi=who>=2
    monitor=(who%2)==1
    q=np.full((n,4),.99)
    weights=np.full((n,4),.25)
    weights[~multi]=[0.,1.,0.,0.]
    residual=np.zeros(n)
    counts=np.zeros(n)
    accum=np.zeros((n,9))
    for t in range(T):
        b=np.sum(weights*q,axis=1)
        wide_now=(monitor&(counts>=64)&(residual>.25*counts)).astype(int)
        mem=x[t,ix,:,0]
        a,reading,side,free,c=action(model,b,mem,lambda a:np.where(a==0,0,x[t,ix,(a-1)//2,1+(a-1)%2]))
        pos=b*model.n
        u=np.minimum(pos.astype(int),model.n-1)
        f=pos-u
        now=np.zeros(n)
        for j in range(4):
            now+=weights[:,j]*((1-f)*plans[wide_now,j,u,c]+f*plans[wide_now,j,u+1,c])
        check=(~free)&(now>1.e-10)
        observed=reports[t,ix,side]
        chosen=mem[np.arange(n),side]
        # Only unprobed decisions supply the estimate of excess outcome variance.
        residual+=np.where(a==0,(observed-model.mu[chosen])**2-var[chosen],0.)
        counts+=a==0
        seen=check|free
        sample=np.where(free,reading,-1)
        j=np.where(check)[0]
        sample[j]=x[t,ix[j],side[j],1]
        k=np.where(seen)[0]
        y=(observed[k,None]>=model.edge[chosen[k]]).sum(1)
        l=lr[wide_now[k],c[k],sample[k],y,None]
        rho=1-q[k]+q[k]*l
        weights[k]*=rho
        weights[k]/=weights[k].sum(1,keepdims=True)
        q[k]=q[k]*l/rho
        q=rates+(1-2*rates)*q
        # Outcome evaluator.
        bad=d['fault'][scene][t,ix]
        actual=d['y'][t]
        miss=actual[ix,side]-actual.min(1)[ix]
        accum[:,0]+=miss+PRICE*(a>0)+PRICE*check
        accum[:,1]+=check
        accum[:,2]+=wide_now
        accum[:,3]+=(1.-bad-b)**2
        accum[:,4]+=(b<.2)&~bad
        accum[:,5:]+=weights
    out=[]
    for j in range(n):
        v=accum[j]/T
        out.append(dict(scene=scene+'_'+str(sigma),method=methods[who[j]],rep=ix[j],total=v[0],
            audits=accum[j,1],wide=v[2],brier=v[3],false_low=v[4],
            slow=v[5],medium=v[6],fast=v[7],rapid=v[8]))
    return out
def main():
    tr,va,te,scale=bank()
    model=Learner(tr,scale)
    wide,var=broaden(model,tr,scale)
    normal=[np.load(ROOT/'slow.npy'),model.solve(),np.load(ROOT/'fast.npy'),np.load(ROOT/'rapid.npy')]
    broad=[wide.solve(h) for h in [1/3072,H0,1/192,1/32]]
    rows=[]
    # Additional unseen trajectory seeds. No reuse for tuning.
    d=generate(te,scale,model,reps=64,seed=60521)
    for scene in ['stable','recover','short','permanent']:
        for sigma in ([0.,.35,.70,1.,1.5] if scene!='permanent' else [0.]):
            r=run_extra(model,wide,var,[normal,broad],d,scene,sigma)
            rows+=r
            print(scene,sigma,[(a['method'],round(a['total'],6)) for a in agg(r)])
    save('extra.csv',rows)
    save('extra_summary.csv',agg(rows))
if __name__=='__main__':
    main()
