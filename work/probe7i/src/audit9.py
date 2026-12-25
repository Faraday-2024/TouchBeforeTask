"""Independent parity, information-boundary, and metering checks."""
from loop9 import *

def confirm_timers(tab,w,h,pol):
    health=fixed_policy(tab.lib.m,tab.lib.m.pred)[0]
    ninit=0
    for j in range(w.n):
        opened=-H
        k=-1
        done=True
        allow=False
        first_positive=False
        for t,v in enumerate(h[:,j]):
            act,pick,audit,buy,add,s,p,rev,x,d,ch,large,restart,begin,choose,permit,second,settled,removed,target=map(int,v)
            codes=w.obs[t,j,:,0]
            code=codes[pick]
            measured=act>0 and int(act>2)==pick
            signal=(act-1)%2
            free=(audit<0 or add==1) and not measured
            wish=health[tuple(codes)]
            candidate=(wish-1)%2
            conflict=wish>0 and (not act or signal!=candidate)
            assert bool(begin)==bool(t>=opened+H and free and conflict and tab.lib.high[candidate,code])
            if begin:
                k=candidate
                opened=t
                done=False
                allow=False
                ninit+=1
            assert bool(choose)==(t==opened+DECIDE)
            if choose:allow=bool(permit)
            elif permit:raise AssertionError('permission without decision')
            can=not done and opened+DECIDE<=t<opened+H
            if pol=='timer' and choose:
                assert bool(removed)==(not first_positive)
                done=True
                can=False
            assert bool(second)==bool(can and allow and free and tab.lib.high[k,code])
            assert bool(add)==bool(begin or second)
            direct=(measured and signal==k) or audit==k
            assert bool(settled)==(can and direct)
            if begin or settled:
                assert target==k
                if add:assert audit==k
                reading=w.read[t,j,pick,k]
                y=int(np.sum(w.feedback[t,j,pick]>=tab.lib.m.edges[code]))
                ll=tab.mix[code,reading if k==0 else MISS,reading if k==1 else MISS,y]
                positive=ll[0]>ll[2+5*k]
                if begin:first_positive=positive
                else:
                    done=True
                    check=(pol.endswith('_erase') or (not first_positive and
                            (pol.endswith('_first') or (not pol.endswith('_keep') and positive))))
                    assert bool(removed)==check
            if not settled and not(pol=='timer' and choose):assert not removed
    return ninit

def audit():
    x=read('train')
    fit=models()
    for key,names in [('learn',RICH),('count',SIMPLE)]:
        raw=array(x,names)
        y=array(x,LABELS)
        sd=raw.std(0)
        sd[sd<1.e-9]=1.
        centered=(raw-raw.mean(0))/sd
        lhs=np.vstack([centered,np.eye(len(names))*np.sqrt(.03*len(raw))])
        rhs=np.vstack([y-y.mean(0),np.zeros((len(names),3))])
        slope=np.linalg.lstsq(lhs,rhs,rcond=None)[0]/sd[:,None]
        np.testing.assert_allclose(slope,fit[key][1:],rtol=0,atol=1e-9)
    print(stamp(),'Independent least squares check passed.',flush=True)
    lib,_,te,scale=load()
    tab=Tables(lib)
    seed=948871
    w,_=make_world(te,lib,scale,seed,['perm_p','perm_s','temp_s','twice_p','r100_s','r60_p'],4)
    mem=w.obs[...,0].copy()
    readings=w.read.copy()
    names=ALL
    h,rec=closed(tab,mem,readings,w.feedback,fit,seed)
    ncheck=0
    for policy in MESH+['timer','empty','count','learn']:
        ncheck+=confirm_timers(tab,w,h[:,names.index(policy)],policy)
    print(stamp(),ncheck,'window openings, actual available pairs and deletion rules checked.',flush=True)
    r=names.index('random')
    starts=np.unique(rec[1],return_index=True)[1]
    starts=starts[rec[0][starts]+H<=T]
    info=[a[starts] for a in rec]
    at,j=info[:2]
    d=branches(tab,w,h[:,r],info)
    both=np.column_stack([d[f] for f in RICH])
    actions={'learn':estimate(both,fit['learn'])[:,1]>0,'count':estimate(both,fit['count'])[:,1]>0,
             'empty':both[:,4]==0}
    t=at+np.arange(H)[:,None]
    for p in MESH+['empty','count','learn']:
        actual=h[:,names.index(p)]
        assert (actual[at,j,13]==1).all()
        true=actual[t,j]
        pay=true[...,0]>0
        cost=w.y[t,j,true[...,1]]-w.y[t,j].min(2)+PRICE*(pay.astype(int)+(true[...,2]>=0))
        if p in actions:
            np.testing.assert_array_equal(actual[at+DECIDE,j,15],actions[p])
            expected=np.where(actions[p],d['offer_discord'],d['wait_discord'])
        else:expected=d[p]
        np.testing.assert_allclose(cost.sum(0),expected,atol=1e-10,rtol=0)
    print(stamp(),len(j),'first windows x 11 arms agree between independent trajectory and fork implementations.',flush=True)
    old,_=explore(tab,mem,readings,w.feedback,['joint','grid','map','backoff','fixed32','now','random'],None,seed)
    for i,p in enumerate(['joint','grid','map','backoff','fixed32','wait_keep','random']):
        np.testing.assert_array_equal(old[:,i,:,:13],h[:,names.index(p),:,:13])
    print(stamp(),'Seven prior arms each reproduced on',T*w.n,'steps.',flush=True)
    path=h[:,names.index('learn')]
    act,pick,audit=path[...,:3].transpose(2,0,1)
    masked=np.full_like(readings,81,dtype=int)
    t,j=np.nonzero(act)
    loc=t,j,(act[t,j]>2).astype(int),(act[t,j]-1)%2
    masked[loc]=readings[loc]
    t,j=np.nonzero(audit>=0)
    loc=t,j,pick[t,j],audit[t,j]
    masked[loc]=readings[loc]
    fb=np.full_like(w.feedback,np.nan)
    idx=np.arange(T)[:,None],np.arange(w.n),pick
    fb[idx]=w.feedback[idx]
    alone,_=closed(tab,mem,masked,fb,fit,123,['learn'])
    np.testing.assert_array_equal(path,alone[:,0])
    print(stamp(),'Masked all unbought signals and unselected outcomes; isolated predictions and actions match.',flush=True)
    at=1518
    mem[at:]=3-mem[at:]
    readings[at:]=7-readings[at:]
    fb=w.feedback.copy()
    fb[at:]=-53.
    new,_=closed(tab,mem[:at+10],readings[:at+10],fb[:at+10],fit,seed)
    np.testing.assert_array_equal(h[:at],new[:at])
    print(stamp(),'Mutating future objects, signals and outcomes leaves all preceding paths unchanged.',flush=True)
if __name__=='__main__':execute('audit9',audit)

