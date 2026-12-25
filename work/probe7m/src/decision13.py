"""Value of testing to change a downstream decision, with all counts integrated exactly."""
from joint13 import *
from functools import lru_cache
from collections import defaultdict
from joint_stats import PANEL
POL=['dec48','dec12','work48','fixed0','fixed1','fixed2','fixed3','fixed4','threshold']
FUTURE=[1024,256]
@lru_cache(None)
def binomial(n):
    s=np.arange(n+1)
    p=flag(.4+np.arange(3)[:,None]*.16)
    y=np.array([math.comb(n,int(i)) for i in s])*(p**s)*(1.-p)**(n-s)
    np.testing.assert_allclose(y.sum(1),1)
    return y
class Payoff:
    def __init__(self):
        self.pr,self.z,self.ids=law(False)
        self.cost=self.z[:,WORK-1]+COST
        self.good=self.cost.min(1)
        self.bin=np.rint(self.z/.16).astype(int)
        self.like=flag(.4+self.z)
        self.by=np.eye(3)[self.bin]
        self.by_loss=(self.by[:,:,:,None]*self.cost[:,None,None,:]).reshape(len(self.pr),-1)
        self.features=np.eye(16)[self.ids]
    def gains(self,w,window,idx):
        # Compute unnormalized joint P(test count)*E[loss | count, action].
        g=np.empty((len(w),15))
        baseline=(w@self.cost).min(1)
        joint=(w@self.by_loss).reshape(len(w),15,3,5)
        for k in range(1,5):
            ix=FEE==k
            prob=binomial(window//k)
            pack=joint[:,ix].transpose(0,1,3,2)
            v=(pack.reshape(-1,3)@prob).reshape(len(w),ix.sum(),5,-1)
            g[:,ix]=baseline[:,None]-v.min(2).sum(2)
        assert g.min()>-1.e-10 and (g.max(1)<=baseline-w@self.good+1.e-10).all()
        p=w@self.like
        fut=w@self.cost
        cov=(w@(self.cost[:,:,None]*self.like[:,None,:]).reshape(len(self.pr),-1)).reshape(len(w),5,15)
        change=cov-fut[:,:,None]*p[:,None]
        tie=(change**2).sum(1)/(p*(1-p)*FEE)
        if idx:g[:,FEE<3]=-1.
        tie=tie/np.maximum(1e-10,tie.max(1,keepdims=True))
        score=np.where(g>=g.max(1,keepdims=True)-1.e-12,tie,-1)
        return g,score.argmax(1)
def regular(rule,shift,step,lean):
    # Balanced in each 48-unit block. Each 12-unit group uses three four-way
    # or four three-way trials. Cycle the three-way settings independent of labels.
    q=step%4
    cnt=lean if rule=='threshold' else np.full_like(shift,int(rule[-1]))
    choice=(q*cnt//4)!=((q+1)*cnt//4)
    return np.where(choice,4,3)
def one(g,core,policy,offset):
    m=g.m
    w=np.tile(core.pr,(m,1))
    i=np.arange(m);ids=g.ids
    count=np.zeros(m,int)
    used=np.zeros((m,4),int)
    stopping={h:np.full(m,16) for h in FUTURE}
    bound={h:np.full(m,16) for h in FUTURE}
    logs=[];out=[]
    active=policy in ('dec48','dec12','work48')
    maxbf=np.zeros(m)
    for step in range(17):
        exp=w@core.cost
        act=exp.argmin(1)
        regret=g.actions[i,act]-g.floor
        pmin=exp.min(1)-w@core.good
        score=w@core.features
        exact=score.argmax(1)==g.mask
        assert np.array_equal(used@np.arange(1,5),np.full(m,step*12))
        logs.append(np.column_stack([regret,act!=0,regret<1.e-12,exact,used,maxbf>=np.log(10.5)]))
        if step==16:break
        for h in FUTURE:
            bound[h]=np.where(pmin*h<=.04*12,np.minimum(step,bound[h]),bound[h])
        if active:
            window=min((16-step)*12,12 if policy=='dec12' else 48)
            vals,a=core.gains(w,window,policy=='work48')
            for h in FUTURE:
                stopping[h]=np.where(vals.max(1)*h<=.04*window,np.minimum(step,stopping[h]),stopping[h])
            size=FEE[a]
        else:
            if step%4==0:lean=np.where(exp[:,0]>.08,2,4)
            size=regular(policy,g.shift[ids],step,lean)
        for rep in range((12//size).max()):
            j=i[rep<12//size]
            if active:which=a[j]
            else:which=np.where(size[j]==4,14,WORK[1+(g.shift[ids[j]]+rep)%4]-1)
            assert (FEE[which]==size[j]).all()
            seen=g.read(count[j],j,which)
            prob=core.like[:,which].T
            weighted=w[j]*np.where(seen[:,None],prob,1-prob)
            w[j]=weighted/weighted.sum(1,keepdims=True)
            used[j,size[j]-1]+=1
            count[j]+=1
            maxbf[j]=np.maximum(maxbf[j],np.log(.5/w[j,0]))
    logvec=np.stack(logs)
    for h in FUTURE:
        rules={str(t*12):np.full(m,t) for t in (0,4,8,12,16)}
        if active:rules['value']=stopping[h]
        rules['bound']=bound[h]
        for label,when in rules.items():
            v=logvec[when,i]
            for j in i:
                out.append(dict(case=NAMES[j//g.n],policy=policy,h=h,stop=label,rep=offset+ids[j],
                    loss=v[j,0]+.04*when[j]*12/h,regret=v[j,0],repair=int(v[j,1]),correct=int(v[j,2]),
                    exact=int(v[j,3]),one=int(v[j,4]),two=int(v[j,5]),three=int(v[j,6]),four=int(v[j,7]),
                    alarm=int(v[j,8]),spent=when[j]*12))
    return out
def evaluate(verify):
    data=[]
    core=Payoff()
    for run,seed in enumerate((1490101,1491101)):
        g=Game(seed,256)
        for a in POL:
            data+=one(g,core,a,run*256)
            log('finished',seed,a)
    table('decisions',data,verify)
if __name__=='__main__':once('decisions',evaluate)

