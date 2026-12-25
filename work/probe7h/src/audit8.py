"""Independent checks of online features, budgets, branch semantics and leakage."""
from trial8 import *
from scoring7e import read
from schedule7g import run as previous

def arithmetic():
    tr=read('train')
    s=read('test')
    models,coef=learn(tr)
    for pol,cols in [('value',FULL),('count',SHORT)]:
        x=array(tr,cols)
        y=array(tr,NAMES)
        sd=x.std(0)
        sd[sd<1.e-9]=1.
        # QR/SVD formulation, with penalty appended as additional rows.
        scale=np.sqrt(len(x)*.03)
        r=np.vstack([(x-x.mean(0))/sd,np.eye(len(cols))*scale])
        t=np.vstack([y-y.mean(0),np.zeros((len(cols),3))])
        slope=np.linalg.lstsq(r,t,rcond=None)[0]/sd[:,None]
        test=array(s,cols)
        truth=(test-x.mean(0))@slope+y.mean(0)
        truth[:,0]=np.clip(truth[:,0],0,1)
        np.testing.assert_allclose(estimate(test,models[pol]),truth,atol=1e-10,rtol=0)
    print(stamp(),'Checked all test fits by least squares with explicit regularization rows.',flush=True)
    for r in tr+s:
        assert (float(r['skip_paid_at'])==-1 and float(r['now_paid_at'])==0)
        d=int(r['later_paid_at'])
        assert d==-1 or D<d<H
        assert int(r['return64'])==int(int(r['skip_daily'])>0)
        for key in ['now','later']:
            assert (float(r['skip_cost'])-float(r[key+'_cost']))==float(r['gain_'+key])
        assert int(r['skip_changed'])==0
    return models

def check_schedule(tab,w,h,pol,models):
    health=fixed_policy(tab.lib.m,tab.lib.m.pred)[0]
    steps=0
    for j in range(w.n):
        ready=0
        target=-1
        pending=False
        counts=[0,0]
        for t,row in enumerate(h[:,j]):
            act,pick,audit,buy,add,s,p,rev,x,d,ch,big,reset,choice,c=map(int,row)
            raw=w.obs[t,j,:,0]
            code=raw[pick]
            measured=act>0 and int(act>2)==pick
            avail=not measured and (audit==-1 or add)
            wish=health[tuple(raw)]
            k=(wish-1)%2
            opportunity=avail and t>=ready and wish>0 and (not act or (act-1)%2!=k) and tab.lib.high[k,code]
            assert opportunity==(choice>=0)
            if t>=ready:pending=False
            actual=False
            if opportunity:
                steps+=1
                target=k
                if pol=='now':assert choice==1
                if pol=='later':assert choice==2
                if pol=='fresh':assert choice==int(not counts[k])
                pending=choice==2
                ready=t+H
                actual=choice==1
            elif pending and t>ready-H+D and avail and tab.lib.high[target,code]:
                actual=True
                pending=False
            assert bool(add)==actual
            if measured:counts[(act-1)%2]=0
            if add:
                assert audit==target
                counts[audit]+=1
    return steps

def check_random(tab,w,h,rec,models):
    t,j,k,choice,x,*_=rec
    for q in range(len(t)):
        i=t[q]
        ch=k[q]
        tape=h[:i,j[q]]
        act,pick,audit=tape[:,0],tape[:,1],tape[:,2]
        obs=(act>0)&((act>2)==pick)&((act-1)%2==ch)
        got=obs|(audit==ch)
        start=np.where(obs)[0][-1]+1 if obs.any() else 0
        recent=np.where(got)[0][-1]+1 if got.any() else 0
        count=((tape[start:,4]>0)&(audit[start:]==ch)).sum()
        freq=np.sum(obs[::-1]*(31/32)**np.arange(i))/32
        np.testing.assert_allclose(x[q,:6],[ch,np.log1p(count),count==0,np.log1p(i-recent),np.log1p(i-start),freq],atol=1e-12,rtol=0)
    u=np.flatnonzero(t+H<=T)
    data=replay(tab,w,h,[a[u] for a in rec])
    z=np.flatnonzero(choice[u]==0)
    for i in z:
        ix=u[i]
        tape=h[t[ix]+1:t[ix]+65,j[ix]]
        act,pick=tape[:,0],tape[:,1]
        count=((act>0)&((act>2)==pick)&((act-1)%2==k[ix])).sum()
        assert data['skip_daily'][i]==count
    assert len(z)>0
    print(stamp(),len(t),'histories independently checked,',len(z),'actual skip paths confirm the response label.',flush=True)

def audit():
    models=arithmetic()
    lib,_,te,scale=load()
    tab=Tables(lib)
    w,_=make_world(te,lib,scale,882431,['perm_p','temp_s','r100_p','twice_s'],3)
    mem=w.obs[...,0].copy()
    data=w.read.copy()
    fb=w.feedback.copy()
    hist,rec=roll(tab,mem,data,fb,ARMS,models,w.seed)
    ref=['joint','map','grid','fixed32','backoff','adapt']
    old=previous(tab,mem,data,fb,ref)
    np.testing.assert_array_equal(hist[:,[ARMS.index(k) for k in ref],:,:13],old)
    print(stamp(),len(ref),'previous policies identical on',T*w.n,'steps each.',flush=True)
    n=sum(check_schedule(tab,w,hist[:,ARMS.index(p)],p,models) for p in BLOCK)
    print(stamp(),n,'decision opportunities and all immediate, deferred and skipped checks verified.',flush=True)
    check_random(tab,w,hist[:,ARMS.index('random')],rec,models)
    v=hist[:,ARMS.index('value')]
    act,pick,audit=v[...,:3].transpose(2,0,1)
    masked=np.full_like(data,100,dtype=int)
    t,j=np.nonzero(act)
    loc=t,j,(act[t,j]>2).astype(int),(act[t,j]-1)%2
    masked[loc]=data[loc]
    t,j=np.nonzero(audit>=0)
    loc=t,j,pick[t,j],audit[t,j]
    masked[loc]=data[loc]
    unknown=np.full_like(fb,np.nan)
    loc=np.arange(T)[:,None],np.arange(w.n),pick
    unknown[loc]=fb[loc]
    alone,_=roll(tab,mem,masked,unknown,['value'],models,0)
    np.testing.assert_array_equal(v,alone[:,0])
    print(stamp(),'Identical choices by isolated value policy with unobserved readings and rewards masked.',flush=True)
    t=1403
    mem[t:]=3-mem[t:]
    data[t:]=7-data[t:]
    fb[t:]=-64
    changed,_=roll(tab,mem[:t+4],data[:t+4],fb[:t+4],ARMS,models,w.seed)
    np.testing.assert_array_equal(hist[:t],changed[:t])
    print(stamp(),'Changed suffix preserves every earlier action.',flush=True)
if __name__=='__main__':execute('audit8',audit)

