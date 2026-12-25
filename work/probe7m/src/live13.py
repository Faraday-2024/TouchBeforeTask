"""A fixed protective action masks change; explore by paid checks or ordinary decisions."""
from analysis13 import weights,info
from core13 import *
N=512
T=768
GAPS=[2,4,8,16,32,64]
RULES=['plan','nopay','protect','now','sample']+['test'+str(d) for d in GAPS]+['open'+str(d) for d in GAPS]
TYPES=['same','shift','fast','return']
COST=.16
P=1/512
def transition(p):return p+(1.-2.*p)*P
def posterior(p,y,d):
    a=flag(.40+d);b=flag(.40)
    u=np.where(y,b,1.-b)*p
    return u/(u+np.where(y,a,1.-a)*(1.-p))
def solve(d,f,size=2001,h=128,paid=True):
    g=np.linspace(0.,1.,size)
    v=np.zeros_like(g)
    q=flag(.40+d)*(1-g)+flag(.40)*g
    hi=posterior(g,True,d);lo=posterior(g,False,d)
    def expected(x):return q*np.interp(hi,g,x)+(1-q)*np.interp(lo,g,x)
    for i in range(h):
        future=np.interp(transition(g),g,v)
        repair=PRICE+future
        open_=d*(1-g)+(1.-f)*future+f*expected(future)
        no=np.minimum(repair,open_)
        ask=COST+expected(no)
        take=ask<no-1.e-12 if paid else np.zeros(len(g),bool)
        v=np.where(take,ask,no)
        if i==0:
            assert not take.any()
            assert np.max(np.abs(v-np.minimum(PRICE,d*(1-g))))<1.e-12
    return take,(open_<repair-1e-12),v
def run_f(d,f,seq,cut,coins,rng):
    j=np.arange(seq.shape[1])
    masks=np.arange(len(RULES))
    times=len(seq)
    ask,release,value=solve(d,f)
    _,only,_=solve(d,f,paid=False)
    p=np.zeros((len(masks),len(j)))
    def loc(v):return np.rint(2000*v).astype(int)
    stats={name:np.zeros_like(p) for name in 'loss regret probe fee natural release wrong missed alert delay censored read128 open128 loss128 brier pre_alert'.split()}
    stats['delay'][:]=times-cut[None]
    stats['censored'][:]=1
    due=np.zeros((times,len(GAPS)),bool)
    for i,step in enumerate(GAPS):due[:,i]=(np.arange(times)+1)%step==0
    take=np.zeros(p.shape,bool)
    # Initial history favors the old mechanism. All policies receive only the selected observations.
    for t in range(times):
        take[0]=ask[loc(p[0])]
        take[5:11]=due[t,:,None]
        state=seq[t]
        probe=coins[t,0]<flag(.40+d*(~state))
        p=np.where(take,posterior(p,probe,d),p)
        action=d*(1-p)<PRICE-1.e-12
        action[0]=release[loc(p[0])]
        action[1]=only[loc(p[1])]
        action[2]=False
        action[4]=rng[t]<p[4]
        action[11:]|=due[t,:,None]
        natural=action&(coins[t,1]<f)
        signal=coins[t,2]<flag(.40+d*(~state))
        p=np.where(natural,posterior(p,signal,d),p)
        if not f:assert np.allclose(p[1],p[3],atol=1.e-10,rtol=0)
        assert not (take[1:5]).any()
        new=(p>=.9)
        late=t>=cut
        follow=late&(t<cut+128)
        hit=new&late&(stats['censored']>0)
        stats['censored'][hit]=0
        stats['delay']=np.where(hit,t-cut+1,stats['delay'])
        regret=np.where(action,(~state)*(d-PRICE),state*PRICE)
        paid=COST*take
        loss=regret+paid
        stats['loss']+=loss/times
        stats['regret']+=regret/times
        stats['probe']+=take
        stats['fee']+=paid/times
        stats['natural']+=natural
        stats['release']+=action/times
        stats['wrong']+=(action&~state)/times
        stats['missed']+=(~action&state)/times
        stats['alert']=np.maximum(stats['alert'],new)
        stats['pre_alert']=np.maximum(stats['pre_alert'],new&~late)
        stats['read128']+=((p>.5)&follow)/128
        stats['open128']+=(action&follow)/128
        stats['loss128']+=loss*follow/128
        stats['brier']+=(p-state)**2/times
        p=transition(p)
    np.testing.assert_allclose(stats['fee'],stats['probe']*COST/times,atol=1e-11)
    np.testing.assert_allclose(stats['loss'],stats['regret']+stats['fee'],atol=1e-11)
    np.testing.assert_allclose(stats['regret'],stats['wrong']*(d-PRICE)+stats['missed']*PRICE,atol=1e-11)
    return stats,ask,release,value
def run_live(check):
    rng=np.random.default_rng(1510101)
    n=N
    cuts=rng.integers(192,449,n)
    late=np.arange(T)[:,None]>=cuts
    rapid=np.tile(((np.arange(T)//128)%2).astype(bool)[:,None],(1,n))
    seq=np.concatenate([np.zeros_like(late),late,rapid,late&(np.arange(T)[:,None]<cuts+160)],1)
    cut=np.tile(cuts,len(TYPES))
    coins=np.tile(rng.random((T,3,n)),(1,1,len(TYPES)))
    coin=np.tile(rng.random((T,n)),(1,len(TYPES)))
    out=[];grid=[]
    for f in (0.,1.,.25):
        for d in (.16,.32):
            values,ask,act,value=run_f(d,f,seq,cut,coins,coin)
            for i in range(2001):
                grid.append(dict(rate=f,d=d,p=i/2000,probe=int(ask[i]),release=int(act[i]),value=value[i]))
            for k,c in enumerate(TYPES):
                for r,policy in enumerate(RULES):
                    for j in range(n):
                        ix=k*n+j
                        out.append(dict(rate=f,d=d,case=c,policy=policy,rep=j,cut=cuts[j],
                            **{key:z[r,ix] for key,z in values.items()}))
            log('solved',f,d)
    table('live',out,check);table('live_grid',grid,check)
if __name__=='__main__':once('live',run_live)

