"""Online interface shared by the final study and the single-agent example."""
import numpy as np
from exact import Exact,decide
from active import PRICE
from belief import HAZARD,MISS

class Rare(Exact):
    def __init__(self,model):
        super().__init__(model,True)
        # The labels are bit masks, so 0,1,2,4 are the four simple explanations.
        w=np.where(np.isin(self.index,[0,1,2,4]),.97,.03)/4
        update=np.tile(w,(8,1))
        np.fill_diagonal(update,0)
        update/=update.sum(1,keepdims=True)
        self.prior=.03*update[0]
        self.prior[0]=.97
        self.transition=(1-HAZARD)*np.eye(8)+HAZARD*update
        np.testing.assert_allclose(self.transition.sum(1),1)

    def learn(self,b,code,s,p,fb):
        y=(fb[:,None]>=self.m.edges[code]).sum(1)
        w=b*self.like[code,s,p,y]
        z=w.sum(1,keepdims=True)
        post=np.where(z>0,w/np.maximum(1e-30,z),b)
        return post@self.transition

class AgentBatch:
    """Each row denotes an isolated controller. Never pass the unchosen feedback."""
    def __init__(self,x,n=1,weight=2.,trust=False):
        self.x=x
        self.n=n
        self.b=np.tile(x.prior,(n,1))
        self.weight=weight
        self.trust=trust
        if trust:
            self.b[:]=0
            self.b[:,0]=1
        self.idx=np.arange(n)
        self.ready=0

    def request(self,mem):
        assert self.ready==0 and mem.shape==(self.n,2)
        self.mem=mem
        self.q=self.x.marginal(self.b)
        self.a=self.x.m.probe(self.q,mem)
        self.ready=1
        return self.a

    def select(self,reading):
        assert self.ready==1 and np.array_equal(reading==MISS,self.a==0)
        self.read=reading
        self.pick,self.c=self.x.m.choose(self.q,self.mem,self.a,reading)
        self.ready=2
        return self.pick

    def review(self):
        assert self.ready==2
        self.ready=3
        if self.weight==0:
            self.gain=np.zeros((self.n,2))
        else:
            self.gain=self.x.information(self.b,self.c)
        self.best=np.where(self.c<4,self.gain.argmax(1),(self.c<36).astype(int))
        act,self.bid=decide(self.gain,self.c,self.weight)
        return act

    def observe(self,actual,extra,feedback):
        assert self.ready==3 and np.array_equal(actual==-1,extra==MISS)
        assert not np.any(((actual==0)&(self.c>=4)&(self.c<36))|((actual==1)&(self.c>=36)))
        code=self.mem[self.idx,self.pick]
        s=np.where(actual==0,extra,np.where((self.c>=4)&(self.c<36),self.read,MISS))
        p=np.where(actual==1,extra,np.where(self.c>=36,self.read,MISS))
        if not self.trust:
            self.b=self.x.learn(self.b,code,s,p,feedback)
        self.ready=0
