"""Causal retry scheduling for 07G. No event times, counterfactual readings or rewards."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7f'/'src'))
from trial7f import Joint,first_read,np,gate,PRICE,MISS,Tables,load,World,T,environment,normal_choice,unpack,stamp,save,execute
from control import fixed_policy,HAZARD
from weighted import LEVELS

POL=['joint','map','grid','dispute','clock','once','backoff','fixed32','adapt']
TIMERS=['backoff','fixed32','adapt']

def impact(tab,prior,post,code,k,fb):
    # Counterfactual update for the same selected outcome without the extra reading.
    y=(fb[:,None]>=tab.lib.m.edges[code]).sum(1)
    w=prior*tab.mix[code,MISS,MISS,y]
    z=w.sum(1,keepdims=True)
    bare=np.divide(w,z,out=prior.copy(),where=z>0)
    rate=6*HAZARD/5
    bare=bare*(1-rate)+tab.reset*rate
    v=(post-bare)[:,2:].reshape(-1,2,5)
    return np.abs(v[np.arange(len(k)),k]@(1+LEVELS))

class Retry:
    def __init__(self,tab,n,pols=POL):
        self.p=np.repeat(pols,n)
        self.r=np.arange(len(self.p))
        self.timer=np.isin(self.p,TIMERS)
        self.clk=self.p=='clock'
        self.once=self.p=='once'
        self.regular=self.p=='dispute'
        self.spent=np.zeros(len(self.p),bool)
        self.healthy=fixed_policy(tab.lib.m,tab.lib.m.pred)[0]
        self.high=tab.lib.high
        self.age=np.zeros((len(self.p),2),int)
        self.due=np.zeros_like(self.age)
        self.last=np.zeros_like(self.age)
        self.base=[x if x in ['grid','map'] else 'joint' for x in pols]
    def propose(self,t,a):
        audit,buy=a.review()
        free=(audit<0)&(a.c<4)
        high=self.high[:,a.code].T
        wish=self.healthy[a.mem[:,0],a.mem[:,1]]
        k=(wish-1)%2
        conflict=(wish>0)&((a.a==0)|(((a.a-1)%2)!=k))&high[self.r,k]
        due=t>=self.due[self.r,k]
        directed=(self.regular|(self.once&~self.spent)|(self.timer&due))&conflict
        scores=np.where(high,self.age,-1)
        wait=self.clk&(scores.max(1)>=64)
        target=np.where(wait,scores.argmax(1),k)
        add=free&(directed|wait)
        self.spent|=add
        audit[add]=target[add]
        self.q=q=np.flatnonzero(add&self.timer)
        self.before=a.dist[a.local[q]]
        return audit,buy,add
    def update(self,t,a,extra,fb):
        audit=a.audit
        seen=a.c>=4
        k=(a.a-1)%2
        task=seen[:,None]&(k[:,None]==np.array([0,1]))
        got=task|(audit[:,None]==np.array([0,1]))
        self.age=np.where(got,0,self.age+1)
        reset=(task&(self.last>0)).any(1)
        self.last[task]=0
        self.due[task]=0
        a.observe(extra,fb)
        delay=np.zeros(len(self.p),int)
        change=np.zeros_like(delay)
        big=np.zeros_like(delay)
        q=self.q
        if len(q):
            c=audit[q]
            sig=impact(a.tab,self.before,a.dist[a.local[q]],a.code[q],c,fb[q])
            prev=np.maximum(4,self.last[q,c])
            use=(sig>=.10)&(self.p[q]=='adapt')
            nxt=np.where(use,np.maximum(4,prev//2),np.minimum(128,prev*2))
            nxt=np.where(self.p[q]=='fixed32',32,nxt)
            self.last[q,c]=delay[q]=nxt
            self.due[q,c]=t+1+nxt
            change[q]=np.sign(nxt-prev)
            big[q]=(sig>=.10)
        return delay,change,big,reset

def run(tab,mem,read,feedback,pols=POL,cls=Retry):
    n=mem.shape[1]
    ids=np.tile(np.arange(n),len(pols))
    sched=cls(tab,n,pols)
    a=Joint(tab,sched.base,n,gate(),shadows=False)
    trace=np.empty((len(mem),len(ids),13),np.int16)
    for t in range(len(mem)):
        act=a.request(mem[t,ids])
        x=first_read(act,ids,read[t])
        pick=a.select(x)
        audit,buy,add=sched.propose(t,a)
        extra=np.full(len(ids),MISS,int)
        u=np.flatnonzero(audit>=0)
        extra[u]=read[t,ids[u],pick[u],audit[u]]
        d,ch,big,reset=sched.update(t,a,extra,feedback[t,ids,pick])
        trace[t]=np.column_stack([act,pick,audit,buy,add,sched.age,a.reverse,x,d,ch,big,reset])
    np.testing.assert_allclose(a.dist.sum(1),1,rtol=0,atol=1e-12)
    return trace.reshape(len(mem),len(pols),n,-1)

