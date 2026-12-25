"""Experiments on supports that were unreachable under the old one-switch intervention."""
from core13 import *
from analysis13 import weights,info
N=384
NAMES=['stay16','stay32','end16','end32','null','one','three','four','weak','exacttwo']
RULE=['info','impact','single','cap3','monotone','all','two','three','mix3','mix2','old']
STAGES=[48,96,192]
COUNT=np.array([i.bit_count() for i in range(16)])
SET=np.arange(1,16)
FEE=COUNT[1:]
WORK=np.array([15,14,13,11,7])
COST=np.array([0,.08,.08,.08,.08])
def law(monotone=False):
    atoms=[(0,0,0.)];prior=[.5]
    for k in SET:
        stops=[4] if monotone else list(range(COUNT[k],5))
        for j in stops:
            for d in (.16,.32):
                atoms.append((k,j,d));prior.append(.5/15/len(stops)/2)
    ids=np.array([z[0] for z in atoms])
    z=np.array([[d*float((s&k)==k and COUNT[s]<=j) for s in SET] for k,j,d in atoms])
    pr=np.asarray(prior)
    np.testing.assert_allclose(pr.sum(),1.)
    return pr,z,ids
class Game:
    def __init__(self,seed,n=N):
        rng=np.random.default_rng(seed)
        self.n=n;self.names=NAMES;self.m=n*len(NAMES)
        self.ids=np.arange(self.m)%n
        self.coins=rng.random((192,n))
        self.tie=rng.random((192,n,15))
        order=rng.random((n,4)).argsort(1)
        self.shift=rng.integers(0,1000,size=n)
        truth=[];real=[]
        for name in NAMES:
            size={'one':1,'three':3,'four':4}.get(name,2)
            mask=(1<<order[:,:size]).sum(1)
            delta={'weak':.11,'null':0.}.get(name,.16 if name.endswith('16') else .32)
            ok=(SET[None,:]&mask[:,None])==mask[:,None]
            if name.startswith('end'):ok&=FEE<4
            if name=='exacttwo':ok&=FEE==2
            truth.append(ok*delta)
            real.append(mask)
        self.truth=np.vstack(truth)
        self.mask=np.concatenate(real)
        self.actions=self.truth[:,WORK-1]+COST
        self.floor=self.actions.min(1)
        for j in range(2):
            i=j*n+np.arange(n)
            assert np.array_equal(self.truth[i,:14],self.truth[i+2*n,:14])
            assert not np.any(self.truth[i][:,FEE==1])
            assert (self.actions[i,0]>self.floor[i]).all()
            assert (self.actions[i+2*n,0]==self.floor[i+2*n]).all()
    def read(self,t,index,a):
        return self.coins[t,self.ids[index]]<flag(.40+self.truth[index,a])
def cycle(rule):
    if rule in ('mix2','mix3'):
        k=int(rule[-1])
        # Interleave trials with the same total cost for the four-way and k-way designs.
        entries=[]
        for size in [4,k]:
            for i in range(24//size):entries.append(((i+.5)*size,size,i))
        return [p[1:] for p in sorted(entries)]
    return []
def select(rule,post,z,prob,prior_entropy,remaining,tie,ordinal,offset,mix):
    if rule in ('two','three','all','single','mix2','mix3'):
        k={'two':2,'three':3,'all':4,'single':1}.get(rule)
        if mix:k,pos=mix[ordinal%len(mix)];pos+=(ordinal//len(mix))*(24//k)
        else:pos=ordinal
        on=np.where(FEE==k)[0]
        sel=on[(offset+pos)%len(on)]
        assert (FEE[sel]<=remaining).all()
        return sel
    pred=post@prob
    if rule=='impact':
        mu=post@z[:,WORK-1]
        scores=np.zeros_like(pred)
        for j in range(5):
            joint=post@(prob*z[:,WORK[j]-1,None])
            scores+=(joint-mu[:,j,None]*pred)**2
        scores/=pred*(1-pred)
    else:
        scores=hb(pred)-post@prior_entropy
    scores=scores/FEE+1.e-14*tie
    scores[FEE[None,:]>remaining[:,None]]=-1
    if rule=='cap3':scores[:,14]=-1
    return scores.argmax(1)
def trial(g,rule):
    pr,z,ids=law(rule=='monotone')
    p=flag(.40+z)
    ent=hb(p)
    occur=np.eye(16)[ids]
    a=np.arange(g.m)
    post=np.tile(pr,(g.m,1))
    spent=np.zeros(g.m,int)
    trials=np.zeros(g.m,int)
    usage=np.zeros((g.m,4),int)
    evidence=np.zeros(g.m);peak=evidence.copy()
    out=[]
    trace=[]
    mix=cycle(rule)
    for budget in STAGES:
        while rule!='old':
            ix=a[spent<budget]
            if not len(ix):break
            j=g.ids[ix]
            t=trials[ix]
            w=post[ix]
            action=select(rule,w,z,p,ent,budget-spent[ix],g.tie[t,j],int(t[0]),g.shift[j],mix)
            if mix:assert (t==t[0]).all()
            k=FEE[action]
            y=g.read(t,ix,action)
            likelihood=p[:,action].T
            ll=np.where(y[:,None],likelihood,1.-likelihood)
            mass=w*ll
            den=mass.sum(1)
            post[ix]=mass/den[:,None]
            evidence[ix]+=np.log(den/ll[:,0])
            # Alternative-only odds have a factor 2 minus the null likelihood.
            peak[ix]=np.maximum(peak[ix],evidence[ix])
            usage[ix,k-1]+=1
            spent[ix]+=k
            trials[ix]+=1
            assert (spent[ix]<=budget).all()
            if rule=='cap3':
                m=g.n
                assert np.array_equal(post[:2*m],post[2*m:4*m])
                assert not usage[:,3].any()
        assert (spent==(0 if rule=='old' else budget)).all()
        assert (usage@np.arange(1,5)==spent).all()
        report=post@z[:,WORK-1]
        chosen=(report+COST).argmin(1) if rule!='old' else np.zeros(g.m,int)
        regret=g.actions[a,chosen]-g.floor
        if rule in ('single','cap3'):
            assert np.array_equal(chosen[:g.n*2],chosen[2*g.n:4*g.n])
        mask_prob=post@occur
        target=mask_prob.argmax(1)
        exact=target==g.mask
        identified=(exact&(mask_prob.max(1)>.9))
        high=chosen>0
        correct=regret<1.e-10
        alarm=peak>=np.log(10.5)
        np.testing.assert_allclose(post.sum(1),1.,rtol=0,atol=1e-10)
        for i in a:
            out.append(dict(case=NAMES[i//g.n],policy=rule,stage=budget,rep=g.ids[i],
                loss=regret[i]+.04*spent[i]/1024,short=regret[i]+.04*spent[i]/256,
                regret=regret[i],repair=int(high[i]),correct=int(correct[i]),exact=int(exact[i]),certain=int(identified[i]),
                alarm=int(alarm[i]),spent=spent[i],trials=trials[i],one=usage[i,0],two=usage[i,1],three=usage[i,2],
                four=usage[i,3],chosen=chosen[i],true_mask=g.mask[i],guess=target[i]))
    log('completed',rule)
    return out
def run_game(verify):
    g=Game(1471301)
    data=[]
    for p in RULE:data+=trial(g,p)
    table('joint',data,verify)
if __name__=='__main__':once('joint',run_game)

