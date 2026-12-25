"""07F environment and accounting. All hypothetical branches are scored externally."""
from policy import *
from experiment7e import load,World,T,gate,environment,save,stamp,csv,execute
import hashlib

N=64
SEED=811309
SHIFT=813137
def levels(*rates):return ['r%d_%s'%(a,k) for a in rates for k in 'sp']
CASES=['stable','mix','plus','minus']+levels(0,40,60,80,100)
EXTRA=[s+'_'+k for s in ['brief','fade'] for k in 'sp']

def first_read(action,batch,read):
    out=np.full(len(action),MISS,int)
    u=np.flatnonzero(action>0)
    out[u]=read[batch[u],(action[u]>2).astype(int),(action[u]-1)%2]
    return out
def interact(tab,mem,read,feedback,pols=ARMS,shadows=True,cls=Joint):
    n=mem.shape[1]
    b=np.tile(np.arange(n),len(pols))
    a=cls(tab,pols,n,gate(),shadows=shadows)
    trace=np.empty((len(mem),len(b),7),np.int8)
    other=None
    if shadows:
        sample=np.tile(np.arange(n),len(COUNTER))
        other=np.empty((len(mem),len(sample),2),np.int8)
    for t in range(len(mem)):
        act=a.request(mem[t,b])
        x=first_read(act,b,read[t])
        choice=a.select(x)
        audit,buy=a.review()
        y=np.full(len(b),MISS,int)
        u=np.flatnonzero(audit>=0)
        y[u]=read[t,b[u],choice[u],audit[u]]
        trace[t]=np.column_stack([act,choice,audit,buy,a.reverse,a.mode,x])
        a.observe(y,feedback[t,b,choice])
        if shadows:
            # Scorer has no path to pass any of these counterfactuals back.
            action=a.shadow_actions
            bins=first_read(action,sample,read[t])
            other[t,:,0]=action
            other[t,:,1]=a.shadow_picks[np.arange(len(sample)),bins]
    np.testing.assert_allclose(a.dist.sum(1),1,atol=1e-12)
    if shadows:other=other.reshape(len(mem),len(COUNTER),n,2)
    return trace.reshape(len(mem),len(pols),n,7),other

def normal_choice(m,mem,act,x):
    side=(act>2).astype(int)
    k=(act-1)%2
    i,j=mem.transpose(2,0,1)
    normal=m.pred[k,np.where(side==0,i,j),x%8]
    return np.where(act==0,m.avg[j]<m.avg[i],np.where(side==0,normal>m.avg[j],normal<m.avg[i]))

def unpack(case,pol,d):
    for r in range(len(next(iter(d.values())))):
        yield dict(case=case,policy=pol,rep=r,**{k:int(a[r]) if a.dtype.kind in 'biu' else float(a[r]) for k,a in d.items()})

def score(w,m,case,event,h,o,pols=ARMS):
    start,k,strength,length=event
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    eventon=(start>=0)&(t>=start)&(t<start+length)
    post=(start>=0)&(t>=start+length)&(t<start+length+384)
    best=w.y.min(2)
    ref=h[:,pols.index('grid')]
    refact=ref[...,0]
    refpick=ref[...,1]
    mode=ref[...,5]>=0
    enter=np.where(mode.any(0),mode.argmax(0),T)
    before=t<enter
    rows=[]
    shadows=[]
    for i,name in enumerate(pols):
        act,pick,audit,buy,rev,gate_mode,x=h[:,i].transpose(2,0,1)
        assert np.all((x==MISS)==(act==0))
        assert np.all((buy==0)|(audit>=0))
        pay=act>0
        original=(audit>=0)&(buy==0)
        reverse=rev.astype(bool)
        assert np.all(~reverse|pay)
        regret=w.y[t,j,pick]-best
        fee=PRICE*(pay.astype(int)+original+buy)
        cost=fee+regret
        normal=normal_choice(m,w.obs[...,0],act,x)
        effective=reverse&(normal!=pick)
        valid=(strength>0)&(((act-1)%2)==k)
        true=reverse&valid
        wrong=reverse&~valid
        change=(pick!=refpick)|(act!=refact)
        first=np.where(reverse.any(0),reverse.argmax(0),T)
        fields=dict(onset=start,first=first,pre=(first<start),any_reverse=reverse.any(0),
            altered_any=effective.any(0),any_wrong=wrong.any(0),wrong_choice=(effective&wrong).any(0),
            correct_any=true.any(0),reverse=reverse.sum(0),altered=effective.sum(0),
            correct=true.sum(0),wrong=wrong.sum(0),wrong_altered=(wrong&effective).sum(0),
            post_reverse=(reverse&post).sum(0),post_altered=(effective&post).sum(0),
            before_steps=before.sum(0),before_reverse=(reverse&before).sum(0),
            changes=change.sum(0),pick_diff=(pick!=refpick).sum(0),different=change.any(0),
            task=pay.sum(0),review=original.sum(0),buy=buy.sum(0),regret=regret.mean(0),
            fee=fee.mean(0),loss=cost.mean(0),stage_loss=(cost*eventon).sum(0)/length,
            post_loss=(cost*post).sum(0)/384)
        rows.extend(unpack(case,name,fields))
    if o is not None:
        orig=w.y[t,j,refpick]-best+PRICE*(refact>0)
        for i,name in enumerate(COUNTER):
            act,pick=o[:,i].transpose(2,0,1)
            raw=w.y[t,j,pick]-best
            pay=PRICE*(act>0)
            saving=orig-(raw+pay)
            changes=(act!=refact)|(pick!=refpick)
            fields=dict(before=before.sum(0),changed=changes.sum(0),early_changed=(changes&before).sum(0),
                saving=saving.mean(0),before_gain=(saving*before).mean(0),
                before_fee=(((refact>0)*PRICE-pay)*before).mean(0),after_gain=(saving*~before).mean(0),
                stage_gain=(saving*eventon).sum(0)/length,post_gain=(saving*post).sum(0)/384,
                pick_diff=(pick!=refpick).sum(0))
            shadows.extend(unpack(case,name,fields))
    return rows,shadows
def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    shadows=[]
    for seed,cases in [(SEED,CASES),(SHIFT,EXTRA)]:
        w=World(te,lib.m,scale,N,seed)
        for case in cases:
            event=environment(w,lib.m,case)
            h,o=interact(tab,w.obs[...,0],w.read,w.feedback)
            r,z=score(w,lib.m,case,event,h,o)
            rows+=r
            shadows+=z
            print(stamp(),case,'complete',flush=True)
    save('series',rows)
    save('shadow',shadows)
    print(stamp(),len(rows),'closed-loop and',len(shadows),'one-step records',flush=True)
if __name__=='__main__':execute('main',main)
