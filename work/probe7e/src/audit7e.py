"""Independent replay, observability and information flow checks for 07E."""
from experiment7e import *
from trial import run as legacy
from scoring7e import read
from strength import endpoint

def verify():
    lib,_,te,scale=load()
    tab=Tables(lib)
    m=lib.m
    w=World(te,m,scale,6,781987)
    for k,ch in enumerate('sp'):
        for label,code in [('iid',0),('rev',100)]:
            worldcase(w,m,label+'_'+ch)
            ref=w.read
            environment(w,m,'r%d_%s'%(code,ch))
            np.testing.assert_array_equal(w.read,ref)
        start,_,shares,duration=environment(w,m,'brief_'+ch)
        assert np.all(shares.sum(0)==128)
        np.testing.assert_array_equal(w.read[shares==0],w.obs[...,1:][shares==0])
        _,_,shares,_=environment(w,m,'fade_'+ch)
        assert np.all(shares.sum(0)==512.5)
    print(stamp(),'Endpoint tapes exactly reproduce 07D. Durations and restoration verified.',flush=True)
    event=environment(w,m,'r85_s')
    mem=w.obs[...,0].copy()
    h,s=interact(tab,mem,w.read,w.feedback,ARMS)
    orig,_=legacy(lib,mem,w.read,w.feedback,ARMS[:5],gate())
    np.testing.assert_array_equal(h[:,:5,:,:5],orig)
    print(stamp(),'Five original policies identical on',w.n*T,'steps each.',flush=True)
    # Independent estimator from only the logged, actually bought measurements.
    p=ARMS.index('value')
    v=h[:,p]
    for r in range(w.n):
        b=tab.initial.copy()
        transition=(1-6*HAZARD/5)*np.eye(12)+(6*HAZARD/5)*tab.reset[None,:]
        means=[]
        for t in range(T):
            a,pad,review,buy,mode,amount=map(int,v[t,r])
            c=mem[t,r,pad]
            bins=[MISS,MISS]
            if a>0 and int(a>2)==pad:bins[(a-1)%2]=w.read[t,r,pad,(a-1)%2]
            if review>=0:
                assert bins[review]==MISS
                bins[review]=w.read[t,r,pad,review]
            y=np.searchsorted(m.edges[c],w.feedback[t,r,pad],side='right')
            q=lib.like[c,bins[0],bins[1],y]
            probs=[q[0],q[3]]
            dx=[]
            for k in range(2):
                weight=b[2+5*k:7+5*k]
                dx.append(np.average(LEVELS,weights=weight))
                probs.extend([q[1+k]+z*(q[4+k]-q[1+k]) for z in LEVELS])
            means.append(dx)
            posterior=b*probs
            b=(posterior/posterior.sum() if posterior.sum()>0 else b)@transition
        np.testing.assert_allclose(means,s[:,r,:,0],rtol=1e-10,atol=1e-10)
    print(stamp(),'Scalar transition matrix and mixture-likelihood estimates matched the batch filter.',flush=True)
    v=h[:,ARMS.index('grid')]
    assert np.any(v[...,4]>=0)
    visible=np.full(w.read.shape,-95,int)
    act=v[...,0]
    t,r=np.nonzero(act)
    a=act[t,r]
    side=(a>2).astype(int)
    k=(a-1)%2
    visible[t,r,side,k]=w.read[t,r,side,k]
    t,r=np.nonzero(v[...,2]>=0)
    side=v[t,r,1]
    k=v[t,r,2]
    visible[t,r,side,k]=w.read[t,r,side,k]
    fb=w.feedback.copy()
    fb[np.arange(T)[:,None],np.arange(w.n),1-v[...,1]]=np.nan
    w.y=w.line=w.label=w.state=w.aged=None
    censored,_=interact(tab,mem,visible,fb,['grid'])
    np.testing.assert_array_equal(v,censored[:,0])
    print(stamp(),'Grid unchanged with unbought bins poisoned, alternate payoffs removed and state deleted.',flush=True)
    t=1491
    mem[t:]=3-mem[t:]
    new=w.read.copy()
    new[t:]=7-new[t:]
    w.feedback[t:]=-10
    diff,est=interact(tab,mem,new,w.feedback,ARMS)
    np.testing.assert_array_equal(diff[:t],h[:t])
    np.testing.assert_array_equal(est[:t+1],s[:t+1])
    print(stamp(),'All nine action prefixes invariant to changed suffix.',flush=True)
    # Enumerate every possible pair of memory codes. Check all action lookups against direct risks.
    for k,tick in np.ndindex(2,101):
        rho=tick/100
        pred=m.pred.copy()
        pred[k]=(1-rho)*m.avg[:,None]+rho*lib.pred[k][k]
        for i,j in np.ndindex(4,4):
            losses=[min(m.avg[i],m.avg[j])]
            for u,d in [(i,j),(j,i)]:
                for a in [0,1]:
                    losses.append(PRICE+sum(m.pk[a,u,b]*min(pred[a,u,b],m.avg[d]) for b in range(8)))
            act=tab.acts[k,tick,i,j]
            assert losses[act]<=min(losses)+1e-12
            for b in (range(8) if act else [MISS]):
                means=m.avg[[i,j]]
                if act:
                    side=int(act>2)
                    means[side]=pred[(act-1)%2,(i,j)[side],b]
                assert means[tab.pick[k,tick,i,j,b]]<=means.min()+1e-12
    print(stamp(),'Direct enumeration verified all 3,232 task decisions and their conditional choices.',flush=True)

if __name__=='__main__':verify()
