"""Evaluator. Agents are passed no fields of World other than currently offered configuration and purchased flag."""
from core13 import *
MAIN=['G16','G32','R16','R32','S16','S32']
EXTRA=['null','weak','xor','both','harm','natural']
CASES=MAIN+EXTRA
PILOT=96
FOLLOW=256
SEEDS=[1412001,1413001,1414001,1415001]
def bits(n,k):return ((np.arange(n)[:,None]>>np.arange(k))&1).astype(np.int8)
def flipped(x,f):
    return x^(f[:,None]==np.arange(8)).astype(np.int8)
class World:
    def __init__(self,seed,n,names=CASES,steps=FOLLOW):
        self.seed=seed;self.n=n; self.names=names;self.m=m=n*len(names)
        self.ids=ids=np.arange(m)%n
        self.i=np.arange(m)
        rng=np.random.default_rng(seed)
        pairs=rng.random((n,8)).argsort(1)
        inv=pairs.argsort(1)
        self.pos=inv[ids]
        self.match=pairs[self.ids[:,None],inv[self.ids]^1]
        self.order=pairs[ids]
        self.cause=pairs[ids,0];self.shadow=pairs[ids,1]
        self.second=pairs[ids,2]
        self.level=rng.integers(2,size=n)[ids]
        self.time=rng.integers(2,size=n)[ids]
        self.kind=np.repeat(names,n)
        self.d=np.array([dict(null=0.,weak=.08,xor=.32,both=.24,harm=-.24,natural=.16).get(c,
            .16 if c.endswith('16') else .32) for c in self.kind])
        self.avail=np.stack([~np.char.startswith(self.kind,'S'),np.char.startswith(self.kind,'G')],1)
        self.natural=self.kind=='natural'
        self.both=self.kind=='both'
        self.xor=self.kind=='xor'
        q=rng.integers(0,2,size=(PILOT+steps,n,4),dtype=np.int8)
        self.pattern=np.take_along_axis(np.repeat(q,2,axis=2),inv[None],axis=2)
        self.vis=rng.random((PILOT+steps,n))
        self.noise=rng.random((PILOT+steps,n))
        self.hold=np.take_along_axis(np.repeat(bits(16,4),2,axis=1)[None],inv[:,None],axis=2)
        self.hold^=(inv[:,None]%2).astype(np.int8)
        self.hold=self.hold[ids]
        self.changes=np.stack([self.effects(self.hold[:,j]) for j in range(16)],1)
        base=self.changes+BASE[None,None,:,None]
        assert base.min()>=0. and base.max()<=1.
        assert np.array_equal(self.hold[self.i,:,self.cause],1-self.hold[self.i,:,self.shadow])
        self.opt=np.minimum(base[:,:,:2,2],base[:,:,2:,2]+PRICE)
    def effects(self,x):
        j=self.i
        bit=x[j,self.cause]^(self.xor&x[j,self.second].astype(bool))
        here=(bit==self.level)|self.natural
        where=(self.time[:,None]==(np.arange(4)%2))|self.both[:,None]
        allow=(np.arange(4)>=2)|self.natural[:,None]
        ok=here[:,None]&where&allow
        mask=np.ones((self.m,3),bool)
        mask[:,1]=self.avail[:,0]
        mask[:,2]=~(np.char.startswith(self.kind,'R')|np.char.startswith(self.kind,'S'))
        return -self.d[:,None,None]*ok[:,:,None]*mask[:,None,:]
    def offer(self,t):return self.pattern[t,self.ids].copy()
    def observe(self,t,x,c,r):
        # Exact observed law. In S the unobserved missing subset has a different condition mix.
        j=self.i
        dx=self.effects(x)[j,c,r]
        visible=(r!=0)|(self.vis[t,self.ids]<.5)
        value=self.noise[t,self.ids]<flag(BASE[c]+dx)
        return np.where(visible,value.astype(np.int8),-1)
    def evaluate(self,mean):
        # mean: predictive increments for all 16 new settings, middle action/time and readout.
        risk=((mean-self.changes)**2).mean((1,2,3))
        do=mean[:,:,2:,2]+PRICE<mean[:,:,:2,2]
        p=self.changes[:,:,:,2]+BASE
        regret=(np.where(do,p[:,:,2:]+PRICE,p[:,:,:2])-self.opt).mean((1,2))
        return risk,regret,do.mean((1,2))

