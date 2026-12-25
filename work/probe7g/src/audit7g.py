"""Independent loop for timer updates, world and old-arm checks, masked replay."""
from fork import Fork,ARMS
from stress import *
from trial7f import interact
from repair import simulate as old_sim,NAMES
from control import fixed_policy

def audit_actions(tab,mem,read,feedback,h,name):
    # Scalar Bayes filter. No use of impact(), Retry or the controller's state.
    timers=np.zeros((len(h),4),int)
    checked=0
    healthy=fixed_policy(tab.lib.m,tab.lib.m.pred)[0]
    m=tab.lib.m
    for j in range(h.shape[1]):
        due=[0,0]
        wait=[0,0]
        prior=tab.initial.copy()
        age=[0,0]
        for t,z in enumerate(h[:,j]):
            act,pick,audit,buy,add,s,p,rev,x,delay,ch,big,reset=map(int,z)
            code=mem[t,j,pick]
            seen=act>0 and int(act>2)==pick
            k=(act-1)%2
            wanted=healthy[tuple(mem[t,j])]
            channel=(wanted-1)%2
            available=not seen and (audit<0 or add==1)
            dispute=wanted>0 and (not act or channel!=k)
            eligible=available and dispute and tab.lib.high[channel,code] and t>=due[channel]
            assert bool(add)==bool(eligible)
            assert bool(reset)==bool(seen and wait[k])
            if seen:
                due[k]=wait[k]=0
            readings=[MISS,MISS]
            if seen:readings[k]=x
            if audit>=0:
                assert readings[audit]==MISS
                readings[audit]=read[t,j,pick,audit]
            for l,v in enumerate(readings):
                age[l]=(age[l]+1 if v==MISS else 0)
            assert age==[s,p]
            y=np.count_nonzero(feedback[t,j,pick]>=m.edges[code])
            def update(obs):
                v=prior*tab.mix[code,obs[0],obs[1],y]
                posterior=v/v.sum() if v.sum()>0 else prior
                return (1-1.2*HAZARD)*posterior+1.2*HAZARD*tab.reset
            after=update(readings)
            if add:
                assert channel==audit
                def signed(probs):
                    return sum(q if (i<2 or (i-2)//5!=channel) else -q*((i-2)%5)/4
                               for i,q in enumerate(probs))
                diff=abs(signed(after)-signed(update([MISS,MISS])))
                assert big==int(diff>=.10)
                old=wait[channel] or 4
                new=32 if name=='fixed32' else (max(4,old//2) if name=='adapt' and big else min(128,old*2))
                assert delay==new and ch==np.sign(new-old)
                wait[channel]=new
                due[channel]=t+1+new
                checked+=1
            else:assert delay==ch==big==0
            prior=after
    assert checked>0
    print(stamp(),name,checked,'adaptive opportunities verified by scalar posterior, task resets and timers.',flush=True)

def check_fork(tab,mem,read,feedback,h):
    log=run(tab,mem,read,feedback,ARMS,Fork)
    for j in range(h.shape[1]):
        recorded=[False,False]
        fork=None
        for t,row in enumerate(h[:,j]):
            act,pick,audit,buy,add,*_=row
            if act and int(act>2)==pick:recorded[(act-1)%2]=False
            if add:
                if recorded[audit]:
                    fork=t
                    target=audit
                    break
                recorded[audit]=True
        loc=np.flatnonzero(log[:,0,j,9])
        assert len(loc)==int(fork is not None)
        if fork is None:continue
        assert fork==loc[0]
        np.testing.assert_array_equal(log[:fork+1,0,j,:9],h[:fork+1,j,:9])
        for z,skip in [(0,4),(1,64)]:
            candidates=[]
            for t in range(fork+1+skip,len(log)):
                act,pick,audit=log[t,2,j,:3]
                if audit>=0 or (act>0 and int(act>2)==pick):continue
                if tab.lib.high[target,mem[t,j,pick]]:
                    candidates.append(t)
                    break
            np.testing.assert_array_equal(np.flatnonzero(log[:,z,j,10]),candidates)
    print(stamp(),'First repeated disagreement, history before it and earliest eligible retry verified.',flush=True)

def check_world(w,m):
    for case in both('temp')+both('r100'):
        start,k,mask,flip,recovery=scene(w,m,case)
        orig=w.read.copy()
        a,b,level,d=environment(w,m,'r0_'+case[-1] if not flip else case)
        np.testing.assert_array_equal(start,a)
        np.testing.assert_array_equal(w.read,orig)
    for case in PRIMARY:
        start,k,mask,flip,restored=scene(w,m,case)
        np.testing.assert_array_equal(w.read[~mask],w.obs[...,1:][~mask])
        if k>=0:
            np.testing.assert_array_equal(w.read[...,1-k],w.obs[...,2-k])
            assert (mask.sum(0)==(T-start if case.startswith('perm') else 768)).all()
        for u in restored:
            assert ((u+384)<=T).all()
            assert not mask[u+np.arange(384)[:,None],np.arange(w.n)].any()
    print(stamp(),'World timing, recovery windows, untouched channels and reference fault tapes verified.',flush=True)

def audit():
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,10,837421)
    check_world(w,lib.m)
    scene(w,lib.m,'perm_p')
    mem=w.obs[...,0].copy()
    read=w.read.copy()
    fb=w.feedback.copy()
    h=run(tab,mem,read,fb)
    for p in TIMERS:audit_actions(tab,mem,read,fb,h[:,POL.index(p)],p)
    prev=old_sim(tab,mem,read,fb)
    for i,p in enumerate(NAMES):
        np.testing.assert_array_equal(h[:,POL.index(p),:,:9],prev[:,i])
    old,_=interact(tab,mem,read,fb,['grid','joint'],shadows=False)
    np.testing.assert_array_equal(h[:,POL.index('grid')][:,:,[0,1,2,3,7,8]],old[:,0][:,:,[0,1,2,3,4,6]])
    print(stamp(),'Six previous arms reproduced on',len(mem)*w.n,'steps each.',flush=True)
    check_fork(tab,mem,read,fb,h[:,POL.index('dispute')])
    q=h[:,POL.index('adapt')]
    act,pick,audit=q[...,:3].transpose(2,0,1)
    poisoned=np.full_like(read,99,dtype=int)
    t,j=np.nonzero(act)
    loc=t,j,(act[t,j]>2).astype(int),(act[t,j]-1)%2
    poisoned[loc]=read[loc]
    t,j=np.nonzero(audit>=0)
    loc=t,j,pick[t,j],audit[t,j]
    poisoned[loc]=read[loc]
    restricted=np.full_like(fb,np.nan)
    loc=np.arange(T)[:,None],np.arange(w.n),pick
    restricted[loc]=fb[loc]
    np.testing.assert_array_equal(q,run(tab,mem,poisoned,restricted,['adapt'])[:,0])
    t=1831
    mem[t:]=3-mem[t:]
    read[t:]=7-read[t:]
    fb[t:]=-77.
    fresh=run(tab,mem[:t+8],read[:t+8],fb[:t+8])
    np.testing.assert_array_equal(h[:t],fresh[:t])
    print(stamp(),'Isolated adapt replay identical after masking all unbought readings and unchosen feedback. Mutating the suffix preserves all earlier actions.',flush=True)
if __name__=='__main__':execute('audit',audit)

