"""Information boundary, policy-equivalence, calibration and arithmetic checks."""
from trial import *
from stats7d import cutoff,table
from contexts import log
from placebo import CHALLENGE,run_check,donors
from economics import refit
def check():
    lib,_,te,scale=load()
    gate=cutoff()
    m=lib.m
    # Known flip predictions match the independently derived 07C training construction.
    for k in range(2):
        np.testing.assert_allclose(lib.pred[k],refit(m,k),atol=1e-11)
    print('Both conditional mean tables match 07C.',flush=True)
    draws=table('calibration')
    for cut in table('thresholds'):
        peaks=sorted(float(d['peak']) for d in draws if d['case']==cut['case'] and d['policy']==cut['policy'])
        assert len(peaks)==96 and float(cut['cut'])==peaks[91]
    print('Validation order statistics verified, gate =',gate,flush=True)
    w=World(te,m,scale,8,777411)
    worldcase(w,m,'rev_s')
    mem=w.obs[...,0].copy()
    ref,_,_,_=log(m,mem,w.read,w.feedback,w.which,None,w.seed)
    tape,peak=run(lib,mem,w.read,w.feedback,POL,gate)
    old=tape[:,0]
    np.testing.assert_array_equal(old[...,:3],ref[...,[4,3,5]])
    print('Old task request, pad and paid review identical to 06 controller on',w.n*T,'steps.',flush=True)
    fake=donors(te,m,w.n,777713)
    challenge,_,_=run_check(lib,mem,w.read,w.feedback,gate,fake)
    for name in ['old','reuse','value']:
        np.testing.assert_array_equal(tape[:,POL.index(name)],challenge[:,CHALLENGE.index(name)])
    print('Common arms identical under independent challenge runner.',flush=True)
    v=tape[:,POL.index('value')]
    data=np.full(w.read.shape,-91)
    a,b=np.nonzero(v[...,0])
    act=v[a,b,0]
    data[a,b,(act>2).astype(int),(act-1)%2]=w.read[a,b,(act>2).astype(int),(act-1)%2]
    a,b=np.nonzero(v[...,2]>=0)
    data[a,b,v[a,b,1],v[a,b,2]]=w.read[a,b,v[a,b,1],v[a,b,2]]
    fb=w.feedback.copy()
    fb[np.arange(T)[:,None],np.arange(w.n),1-v[...,1]]=np.nan
    w.y=w.state=w.label=w.line=w.aged=None
    private,p=run(lib,mem,data,fb,['value'],gate)
    np.testing.assert_array_equal(v,private[:,0])
    np.testing.assert_array_equal(peak[POL.index('value')],p[0])
    print('Unbought readings poisoned and unchosen outcomes removed for value,',w.n*T,'steps.',flush=True)
    split=1517
    mem2=mem.copy()
    mem2[split:]=3-mem2[split:]
    x=w.read.copy()
    x[split:]=7-x[split:]
    fb=w.feedback.copy()
    fb[split:]=100
    modified,_=run(lib,mem2,x,fb,POL,gate)
    np.testing.assert_array_equal(modified[:split],tape[:split])
    print('Suffix replacement left all',len(POL),'policy prefixes unchanged.',flush=True)
    # Independently enumerate scalar decision losses at each feasible opportunity.
    a=Controller(lib,['value'],w.n,gate)
    opportunities=0
    purchases=0
    for t in range(T):
        q=v[t]
        act=a.request(mem[t])
        first=np.full(w.n,MISS,int)
        idx=np.flatnonzero(act)
        first[idx]=data[t,idx,(act[idx]>2).astype(int),(act[idx]-1)%2]
        pick=a.select(first)
        review,buy=a.review()
        for j in range(w.n):
            if a.c[j]>=4 or (review[j]!=-1 and not buy[j]):continue
            h=a.h[j]
            k=int(h[2]+h[5]>h[1]+h[4])
            expected=False
            if h[k+1]+h[k+4]>.5:
                opportunities+=1
                c=a.code[j]
                tab=lib.like[c,:8,MISS] if k==0 else lib.like[c,MISS,:8]
                tab=tab[:,:,[k+1,k+4]]
                # Compare actions before and after observing R in addition to future Y.
                cost=lib.risks[k]*h[[k+1,k+4],None]
                without=(tab.sum(0)@cost).min(-1).sum()
                with_read=(tab@cost).min(-1).sum()
                expected=64*(without-with_read)>PRICE
            assert buy[j]==expected
            if expected:
                purchases+=1
                assert review[j]==k
        second=np.full(w.n,MISS,int)
        idx=np.flatnonzero(review>=0)
        second[idx]=data[t,idx,pick[idx],review[idx]]
        a.observe(second,w.feedback[t,np.arange(w.n),pick])
    assert purchases>0 and purchases==v[...,3].sum()
    print('Independently integrated actual cost matrices:',opportunities,'opportunities,',purchases,'purchases.',flush=True)
if __name__=='__main__':check()
