"""Cross-checks independent of the control loop and tabulation."""
from prefix import *
from collections import defaultdict
import math, statistics
def close(a,b,tol=1e-9):assert abs(float(a)-float(b))<tol,(a,b)
def find(data,**kw):
    return next(r for r in data if all(r[k]==v for k,v in kw.items()))
def main_check():
    series=rows('series')
    assert len(series)==10368
    for r in series:
        fee=.08*(int(r['task'])+int(r['review']))/3072.
        close(r['fee'],fee)
        close(r['loss'],float(r['regret'])+fee)
        assert int(r['anymis'])==int(int(r['mis'])>0)
    test=rows('test')
    assert len(test)==6564
    co=rows('models')
    grouped=defaultdict(list)
    savings=[]
    for r,z in zip(test,rows('predictions'),strict=True):
        assert all(r[k]==z[k] for k in ['case','rep','step'])
        for policy in ['short','gate']:
            val=math.fsum(float(b['beta'])*(1. if b['key']=='bias' else float(r[b['key']])) for b in co if b['policy']==policy)
            close(val,z[policy])
        if r['case'] not in MAIN:continue
        gain=float(r['skip'])-float(r['buy'])
        close(gain,r['gain'])
        grouped[r['case'],r['channel'],r['outer']].append((gain,val>0))
        savings.append(gain*(val>0))
    perm=0.
    for group in grouped.values():
        # All cyclic shifts give each candidate exactly the same marginal approval probability.
        perm+=math.fsum(math.fsum(gain*group[(i+h)%len(group)][1] for i,(gain,_) in enumerate(group)) for h in range(len(group)))/len(group)
    measured=find(rows('local_paired'),group='main',metric='shuffle')
    close((math.fsum(savings)-perm)/len(savings),measured['diff'])
    print(len(series),'ledgers;',len(test),'predictions; matched-budget expectation via cyclic shifts checked.')
    assert len(rows('train'))==4093
    for name,w in [('gate',len(RICH)),('short',len(BASE))]:
        raw=rows('train')
        x=np.array([[float(r[k]) for k in RICH[:w]] for r in raw])
        y=np.array([float(r['gain']) for r in raw])
        scale=x.std(0)
        scale[scale<1.e-10]=1.
        # Augmented least squares on raw predictors. No normal equation solver here.
        mat=np.vstack([np.column_stack([np.ones(len(x)),x]),
            np.column_stack([np.zeros(w),np.diag(scale*np.sqrt(.03*len(x)))])])
        beta=np.linalg.lstsq(mat,np.r_[y,np.zeros(w)],rcond=None)[0]
        np.testing.assert_allclose(beta,[float(r['beta']) for r in co if r['policy']==name],atol=1.e-8,rtol=0)
    print('Both regression fits match augmented least squares.')
def prospective(tab,va,scale):
    n=4
    cases=['ff','fs','sf','ss','perm','stable']
    mem,read,y,_,_=build(tab,va,scale,n,1157909,cases)
    m=896
    mem,read,y=[v[:m] for v in (mem,read,y)]
    coef=coefficients()
    pol=['score','gate','single','organic']
    h,stats,_,_,(fore,logs)=run(tab,mem,read,y,1157909,pol,coef)
    t=np.arange(m)[:,None]
    j=np.arange(len(mem[0]))
    a,pick,req,rev,x,extra=h[:,0].transpose(2,0,1)
    hidden=np.full_like(read,98)
    u,v=np.where(a>0)
    hidden[u,v,(a[u,v]>2).astype(int),(a[u,v]-1)%2]=x[u,v]
    u,v=np.where(req>=0)
    hidden[u,v,pick[u,v],req[u,v]]=extra[u,v]
    visible=np.full_like(y,np.nan)
    visible[t,j,pick]=y[t,j,pick]
    ctrl,st,_,_,(new,ll)=run(tab,mem,hidden,visible,1157909,['score'])
    np.testing.assert_array_equal(ctrl[:,0],h[:,0])
    np.testing.assert_array_equal(fore,new)
    np.testing.assert_array_equal(ll,logs)
    # Check the prequential score recursion from serialized pre-update losses.
    e=np.zeros(len(j))
    eps=0.
    for step in range(m):
        error=np.abs(sigmoid(e)-fore[step,:,4])
        eps=max(eps,error.max())
        assert error.max()<2.e-5
        actual=logs[step]
        p0=np.exp(-actual[:,1].astype(float))
        p1=np.exp(-actual[:,2].astype(float))
        np.testing.assert_allclose(np.exp(-actual[:,0]),(1-fore[step,:,4])*p0+fore[step,:,4]*p1,rtol=2e-6,atol=1.e-9)
        e=e*(511/512)+actual[:,1].astype(float)-actual[:,2].astype(float)
    split=401
    alt=[v.copy() for v in (mem,read,y)]
    alt[0][split:]=3-alt[0][split:]
    alt[1][split:]=7-alt[1][split:]
    alt[2][split:]+=1.2
    h2,_,_,_,(p2,_)=run(tab,*alt,1157909,pol,coef)
    np.testing.assert_array_equal(h[:split],h2[:split])
    np.testing.assert_array_equal(p2[:split+1],fore[:split+1])
    print('Masked unpurchased data, future mutation and score chronology verified.',m*len(j),'weights, worst discrepancy',eps)
def observer(tab):
    # Integrate over every possible boundary directly, independently of the hazard implementation.
    # Generate visible scalar records while restricting to physically supported bins.
    rng=np.random.default_rng(1158811)
    obs=Observer(tab,1)
    candidates=np.r_[np.repeat(4000,769),np.arange(1024,1793)]
    n=len(candidates)
    # conditional status belief and likelihood of each channel, rate and boundary
    p=np.full((2,2,n),.5)
    mass=np.full_like(p,1/(4*n))
    worst=0.
    for t in range(2176):
        if t:
            flip=np.where((candidates[None,:]<=t)^(np.arange(2)[:,None]==1),1/192,1/12)
            p=p+flip*(1.-2*p)
        c=int(rng.integers(0,4))
        k=int(rng.integers(2))
        x=int(rng.choice(8,p=tab.lib.m.pk[k,c])) if rng.random()<.22 else 8
        s=x if k==0 else 8
        r=x if k==1 else 8
        y=float(tab.lib.m.avg[c]+rng.normal(0,.35))
        result=int(np.searchsorted(tab.lib.m.edges[c],y,side='right'))
        z=tab.lib.like[c,s,r,result]
        if x!=8:
            evidence=z[0]*(1.-p)+z[1:3,None,None]*p
            p=p*z[1:3,None,None]/evidence
            mass*=evidence
            mass/=mass.sum()
        expected=mass[:,:,769:].sum()
        now=obs.observe(t,*[np.array([v]) for v in [c,s,r,y]])[0]
        worst=max(worst,abs(now-expected))
    assert worst<1.e-9,worst
    print('Explicit boundary integration matched the online observer. Largest difference',worst)
def sensitivity(check):
    s=data11('series',LABELS)
    f=data11('forecasts',EXPERTS)
    w=weights(N,1157201)
    results=[]
    for method,refs,table0,metrics in [('score',['keep','fade','blend'],f,['logloss','brier']),('gate',['score','single','organic','wide'],s,['loss'])]:
        for ref in refs:
            mask=np.array([(s[c,method]['zero']==0)&(s[c,ref if method=='gate' else method]['zero']==0) for c in MAIN])
            for field in metrics:
                val=np.array([table0[c,ref][field]-table0[c,method][field] for c in MAIN])
                calc=(w@(val*mask).sum(0))/(w@mask.sum(0))
                lo,hi=np.quantile(calc,[.025,.975])
                results.append(dict(policy=method,ref=ref,metric=field,n=mask.sum(),diff=val[mask].mean(),lo=lo,hi=hi))
    table('supported',results,check,'diagnostics')
def main():
    lib,va,_,scale=load()
    tab=Tables(lib)
    main_check()
    prospective(tab,va,scale)
    observer(tab)
    sensitivity('--verify' in sys.argv)
if __name__=='__main__':run_once('audit',main)
