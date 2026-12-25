"""Common schedule and ordinary task path, no feedback from any experimental contact."""
from policy12 import *
FIX=['none','task','ref','other']
F_SEEDS=[1211003,1212003]
def paired(n):
    j=np.arange(n)
    return np.r_[j,3*n+j],np.r_[n+j,2*n+j]
def fixed(tab,cal,w,offset):
    slot=slots(tab)
    mat=reference_matrix(cal)
    n=w.n
    m=w.m
    allrows=m*len(FIX)
    ids=np.arange(allrows)%m
    mode=np.repeat([-1,0,1,2],m)
    agent=Memory(tab,allrows)
    clocker=Pair(m)
    watch=Context(allrows)
    left,right=paired(n)
    left=np.concatenate([left+a*m for a in range(len(FIX))])
    right=np.concatenate([right+a*m for a in range(len(FIX))])
    div=np.full(len(left),T,int)
    assert np.array_equal(w.cut[ids[left]],w.cut[ids[right]])
    valid=T-32
    totals=np.zeros((7,allrows))
    for t in range(T):
        q=agent.forecast()
        a,pick,c,x,rev,e=choice(tab,slot,q[:m],w.mem[t],w.r[t],np.arange(m))
        sched=clocker.propose(tab,q[:m],t,c,e)
        assert not ((sched>=0)&((~e)|(a>0))).any()
        k=np.where(mode<0,-1,sched[ids])
        b=np.where(k<0,-1,mode)
        s,p,fb,extra=outcome(w,t,ids,a[ids],pick[ids],x[ids],k,b)
        clocker.observe(s[:m],p[:m],sched)
        like=likelihood(tab,mat,c[ids],s,p,fb,k,b,extra)
        shared=div==T
        assert not (shared&((a[ids[left]]!=a[ids[right]])|(k[left]!=k[right]))).any()
        changed=(x[ids[left]]!=x[ids[right]])|(extra[left]!=extra[right])
        div[shared&changed]=t
        unchanged=div==T
        assert not (unchanged&((pick[ids[left]]!=pick[ids[right]])|(fb[left]!=fb[right]))).any()
        if t<valid:totals[0]+=((q[:,4:6]-w.truth[t+32,ids])**2).sum(1)/valid
        totals[1]+=((q[:,:2]-w.truth[t,ids])**2).sum(1)/T
        if t>=T-512:totals[2]+=summary(q)/512
        totals[3]+=k>=0
        totals[4]+=a[ids]>0
        totals[5]+=(like.sum(1)==0)
        agent.update(like)
        end=watch.observe(t,like)
        if unchanged.any():
            assert np.max(np.abs(end[left[unchanged]]-end[right[unchanged]]))<1e-10
        totals[6]=end
    assert (div>=w.cut[ids[left]]).all()
    assert np.array_equal(totals[3,m:2*m],totals[3,2*m:3*m])
    assert np.array_equal(totals[3,m:2*m],totals[3,3*m:])
    np.testing.assert_allclose(agent.p.sum(1),1,rtol=0,atol=1.e-9)
    out=[];twins=[]
    for ai,pol in enumerate(FIX):
        for ci,name in enumerate(MAIN):
            sl=slice(ai*m+ci*n,ai*m+(ci+1)*n)
            future,now,slow,nr,nt,zero,pr=totals[:,sl]
            truth=float(name[0]!=name[1])
            vals=dict(future=future,now=now,slow=slow,right=half(slow if name[1]=='s' else 1-slow),
                review=nr,task=nt,fee=PRICE*(nr+nt),zero=zero,change=pr,
                brier=(pr-truth)**2,correct=half(pr if truth else 1-pr))
            out.extend(record(vals,name,pol,offset))
        for c0,start in enumerate('fs'):
            ss=slice((2*ai+c0)*n,(2*ai+c0+1)*n)
            delay=div[ss]-w.cut[ids[left[ss]]]
            vals=dict(same32=delay>=32,same128=delay>=128,same512=delay>=512,
                same_end=div[ss]==T,delay=delay)
            twins.extend(record(vals,start,pol,offset))
    print(clock(),'fixed',offset,'timing, prefix and expenditure matched.',flush=True)
    return out,twins
def run_fixed(verify):
    tab,cal,raw,scale=setup()
    data=[];pairs=[]
    for j,seed in enumerate(F_SEEDS):
        w=environment(tab,cal,raw,scale,48,seed,False)
        a,b=fixed(tab,cal,w,48*j)
        data+=a;pairs+=b
    table('fixed',data,verify)
    table('twins',pairs,verify)
if __name__=='__main__':run_once('fixed',lambda:run_fixed('--verify' in sys.argv))

