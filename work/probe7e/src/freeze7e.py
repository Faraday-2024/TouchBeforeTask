"""Freeze identical visible histories. Only the scorer is told which channel changed."""
from experiment7e import *
from scoring7e import ci,resamples
from strength import endpoint

LEARN=784511
APPLY=785807
COUNT=128

def signs(tab,h,w,k,at):
    act,pick,audit,buy,mode,amount=h[:,0].transpose(2,0,1)
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    idx=(t>=at-256)&(t<at)
    paid=idx&((audit==k)|((act>0)&((act>2)==pick)&(((act-1)%2)==k)))
    u,v=np.nonzero(paid)
    pad=pick[u,v]
    code=w.obs[u,v,pad,0]
    read=w.read[u,v,pad,k]
    target=w.feedback[u,v,pad]-tab.lib.m.avg[code]
    vote=np.sign(tab.x[k,code,read])*np.sign(target)
    num=np.bincount(v,weights=vote,minlength=w.n)
    den=np.bincount(v,weights=(vote!=0),minlength=w.n)
    return np.where((den>=4)&(num>den/4),100,np.where((den>=4)&(num< -den/4),-1,0))

def histories(tab,w,k):
    stores=[]
    for rate in [35,85]:
        event=environment(w,tab.lib.m,'r%d_%s'%(rate,'sp'[k]))
        trace,shadow=interact(tab,w.obs[...,0],w.read,w.feedback,['value'])
        index=event[0]+512
        x=shadow[index,np.arange(w.n),k]
        guesses={name:np.rint(x[:,i]*100).astype(int) for i,name in enumerate(EST)}
        assert np.all(guesses['flat']==70)
        guesses.update(ignore=np.zeros(w.n,int),full=np.full(w.n,100),
                       pooled=np.full(w.n,60),informed=np.full(w.n,rate),
                       signs=signs(tab,trace,w,k,index),
                       pair_rule=np.where(x[:,0]>.60,85,35))
        stores.append(guesses)
    for l in range(2):stores[l]['swap']=stores[1-l]['grid'].copy()
    return stores

class Apply:
    def __init__(self,tab,w,k):
        self.w=w
        self.k=k
        m=tab.lib.m
        regular,select=fixed_policy(m,m.pred)
        self.act=np.concatenate([tab.acts[k],regular[None]],axis=0)
        self.pick=np.concatenate([tab.pick[k],select[None]],axis=0)
        rng=np.random.default_rng(w.seed+782)
        rng.integers(639,1600,w.n)
        uniform=rng.random(w.obs[...,0].shape)
        self.ends=[endpoint(w,m,k,uniform,donor) for donor in [True,False]]
        self.i,self.j=w.obs[...,0].transpose(2,0,1)
        self.floor=w.y.min(2)

    def play(self,coefficient,rate):
        a=self.act[coefficient,self.i,self.j]
        touch=a>0
        targeted=touch&(((a-1)%2)==self.k)
        t,r=np.nonzero(touch)
        side=(a[t,r]>2).astype(int)
        sensor=(a[t,r]-1)%2
        y=[]
        for obs in self.ends:
            reading=np.full(a.shape,MISS,np.int8)
            reading[t,r]=obs[t,r,side,sensor]
            choose=self.pick[coefficient,self.i,self.j,reading]
            task=np.take_along_axis(self.w.y,choose[...,None],axis=-1)[...,0]
            y.append((task-self.floor+PRICE*touch).mean(0))
        return dict(coefficient=coefficient/100,original=(coefficient<0).astype(int),
                    paid=touch.sum(0),target=targeted.sum(0),
                    loss=(1-rate)*y[0]+rate*y[1]),a

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    learn=World(te,lib.m,scale,COUNT,LEARN)
    apply=World(te,lib.m,scale,COUNT,APPLY)
    rows=[]
    summary=[]
    comparisons=[]
    ranking=[]
    blocks={}
    weights=resamples(COUNT,785908)
    for k,ch in enumerate('sp'):
        guess=histories(tab,learn,k)
        sim=Apply(tab,apply,k)
        keys=list(guess[0])
        for l,rate in enumerate([35,85]):
            case=ch+str(rate)
            for name in keys:
                result,act=sim.play(guess[l][name],rate/100.)
                if name=='grid':
                    if l==0:weak=act
                    else:strong=act
                if name=='swap':
                    np.testing.assert_array_equal(act,sim.act[guess[1-l]['grid'],sim.i,sim.j])
                blocks[case,name]=result
                for j in range(COUNT):
                    rows.append(dict(case=case,rule=name,rep=j,**{f:v[j] for f,v in result.items()}))
        for field in ['paid','target']:
            def both(name):return sum(blocks[ch+str(r),name][field] for r in [35,85])
            np.testing.assert_array_equal(both('grid'),both('swap'))
        a,b=guess[0]['grid'],guess[1]['grid']
        equal=np.all(weak==strong,axis=0)
        ranking.append(dict(channel=ch,n=COUNT,higher=(b>a).sum(),tied=(b==a).sum(),
            lower=(b<a).sum(),changed=(a!=b).sum(),same_action=equal.sum(),
            different_weight_same_action=((a!=b)&equal).sum(),
            task_agree=(weak==strong).mean()))
        print(stamp(),ch,'paired fees identical under crossed histories',flush=True)
    both=['s35','s85','p35','p85']
    sets=dict(both=both,s=both[:2],p=both[2:],low=both[::2],high=both[1::2])
    sets.update({q:[q] for q in both})
    for label,items in sets.items():
        def get(name,field='loss'):return np.mean([blocks[c,name][field] for c in items],axis=0)
        for rule in keys:
            summary.append(dict(case=label,rule=rule,loss=get(rule).mean(),
                         paid=get(rule,'paid').mean()/T,target=get(rule,'target').mean()/T,
                         original=get(rule,'original').mean(),weight_code=get(rule,'coefficient').mean()))
            if rule!='grid':
                comparisons.append(dict(case=label,ref=rule,**ci(get(rule)-get('grid'),weights)))
        comparisons.append(dict(case=label,ref='random_match',**ci((get('swap')-get('grid'))/2,weights)))
    save('frozen_series',rows)
    save('frozen_summary',summary)
    save('frozen_compare',comparisons)
    save('ranking',ranking)
if __name__=='__main__':execute('freeze',main)
