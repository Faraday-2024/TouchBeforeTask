"""Environment, interaction loop and scoring for 07E."""
from weighted import *
from trial import load,World,T,worldcase,stamp,save,csv,hashlib
SEED=781403
N=96
LEVEL=[0,35,50,65,85,100]
CASES=['stable','mix','plus','minus']+['r%d_%s'%(a,k) for a in LEVEL for k in 'sp']

def gate():
    with open('results/frozen.csv',encoding='utf8') as f:
        cuts=set(float(x['gate']) for x in csv.DictReader(f))
    assert cuts=={.9628810111390504}
    return cuts.pop()

def environment(w,m,name):
    if name in ['stable','mix','plus','minus']:
        start,_=worldcase(w,m,name)
        return start,-1,np.zeros((T,w.n)),768
    code,k=name.split('_')
    first,k0=worldcase(w,m,'iid_'+k)
    independent=w.read[...,k0].copy()
    onset,target=worldcase(w,m,'rev_'+k)
    assert np.array_equal(first,onset) and target==k0
    d=np.arange(T)[:,None]-onset
    length=768
    if code=='brief':
        length=128
        share=(d>=0)&(d<length)
    elif code=='fade':
        share=(d>=0)*np.clip((length-d)/512,0,1)
    else:
        share=((d>=0)&(d<length))*(int(code[1:])/100.)
    u=np.random.default_rng(w.seed+979).random(independent.shape)
    # Outside the event both readings must be restored, including after brief events.
    active=(d>=0)&(d<length)
    w.read[...,target]=np.where(active[...,None],np.where(u<share[...,None],
                        w.read[...,target],independent),w.obs[...,target+1])
    return onset,target,share.astype(float),length

def interact(tab,mem,read,feedback,policies,cls=Weighted,**kwargs):
    n=mem.shape[1]
    batch=np.tile(np.arange(n),len(policies))
    a=cls(tab,policies,n,gate(),**kwargs)
    hist=np.empty((len(mem),len(batch),6),np.int8)
    shadow=np.empty((len(mem),n,2,len(EST)),float) if 'value' in policies else None
    for t in range(len(mem)):
        act=a.request(mem[t,batch])
        if shadow is not None:shadow[t]=a.est
        first=np.full(len(batch),MISS,int)
        q=np.flatnonzero(act>0)
        first[q]=read[t,batch[q],(act[q]>2).astype(int),(act[q]-1)%2]
        pick=a.select(first)
        audit,buy=a.review()
        second=np.full(len(batch),MISS,int)
        q=np.flatnonzero(audit>=0)
        second[q]=read[t,batch[q],pick[q],audit[q]]
        hist[t]=np.column_stack([act,pick,audit,buy,a.mode,a.amount])
        a.observe(second,feedback[t,batch,pick])
    assert np.isfinite(a.dist).all()
    np.testing.assert_allclose(a.dist.sum(1),1,atol=1e-12)
    if shadow is not None:
        assert ((shadow>=-1e-12)&(shadow<=1+1e-12)).all()
    return hist.reshape(len(mem),len(policies),n,6),shadow

def score(w,case,event,policies,hist,shadow):
    start,k,strength,length=event
    time=np.arange(T)[:,None]
    active=(start>=0)&(time>=start)&(time<start+length)
    late=active&(time>=start+length//2)
    after=(start>=0)&(time>=start+length)&(time<start+length+384)
    positive=(strength>0)&active
    j=np.arange(w.n)
    best=w.y.min(2)
    ref=hist[:,policies.index('value')] if 'value' in policies else hist[:,0]
    records=[]
    preds=[]
    for i,pol in enumerate(policies):
        act,pick,review,buy,mode,amount=hist[:,i].transpose(2,0,1)
        assert np.array_equal(amount==-1,mode<0)
        assert np.all((buy==0)|(review>=0))
        task=act>0
        legacy=(review>=0)&(buy==0)
        regret=w.y[time,j,pick]-best
        loss=regret+PRICE*(task.astype(int)+legacy+buy)
        entered=mode>=0
        on=entered&(mode==k)&positive
        using=entered&task&(((act-1)%2)==mode)
        wrong=using&~on
        first=np.where(entered.any(0),entered.argmax(0),T)
        first_use=np.where(using.any(0),using.argmax(0),T)
        chan=mode[np.minimum(first,T-1),j]
        diff=(act!=ref[...,0])|(pick!=ref[...,1])
        fields=dict(onset=start,first=first,first_use=first_use,channel=chan,
            trigger=entered.any(0),use=using.any(0),false_use=wrong.any(0),
            wrong_steps=wrong.sum(0),response=(active&entered&(mode==k)).sum(0),
            act_reverse=using.sum(0),act_target=(using&active&(mode==k)).sum(0),
            reversal_after=(entered&after).sum(0),use_after=(using&after).sum(0),
            late_response=(late&entered&(mode==k)).sum(0),late_use=(late&using&(mode==k)).sum(0),
            late_weight=np.where(late&entered&(mode==k),amount,0).sum(0)/100,
            task=task.sum(0),review=legacy.sum(0),buy=buy.sum(0),lost=regret.mean(0),loss=loss.mean(0),
            event_loss=(loss*active).sum(0)/length,after_loss=(loss*after).sum(0)/384,
            changes=diff.sum(0),different=(pick!=ref[...,1]).sum(0),different_any=diff.any(0))
        if 'value' in policies and pol in ['flat','ridge','grid','reuse','sparse']:
            if pol in ['flat','ridge','grid']:
                r=ref[...,4]>=0
                tick=np.where(r.any(0),r.argmax(0),T)
                np.testing.assert_array_equal(first,tick)
                before=time<tick
                np.testing.assert_array_equal(hist[:,i][before],ref[before])
        for r in j:
            records.append(dict(case=case,policy=pol,rep=r,**{key:int(v[r]) if v.dtype.kind in 'biu'
                    else float(v[r]) for key,v in fields.items()}))
    if k>=0 and shadow is not None:
        for i,name in enumerate(EST):
            x=shadow[:,:,k,i]
            mse=(((x-strength)**2)*late).sum(0)/(length//2)
            avg=(x*late).sum(0)/(length//2)
            for r in j:
                preds.append(dict(case=case,rep=r,estimator=name,mse=mse[r],estimate=avg[r]))
    return records,preds

def simulate(cases=CASES,seed=SEED,n=N,policies=ARMS,prefix='',cls=Weighted,**kwargs):
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,n,seed)
    rows=[]
    forecasts=[]
    for case in cases:
        event=environment(w,lib.m,case)
        h,s=interact(tab,w.obs[...,0],w.read,w.feedback,policies,cls,**kwargs)
        records,preds=score(w,case,event,policies,h,s)
        rows+=records
        forecasts+=preds
        print(stamp(),case,'ok',flush=True)
    save(prefix+'series',rows)
    if forecasts:save(prefix+'forecasts',forecasts)
    print(stamp(),len(rows),'sequence-policy pairs written.',flush=True)

def execute(name,fn):
    print(stamp(),name,sys.version,np.__version__,flush=True)
    lock=Path('results')/(name+'.lock')
    lock.touch(exist_ok=False)
    try:fn()
    finally:lock.unlink()
if __name__=='__main__':execute('main',simulate)
