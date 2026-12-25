"""Interacting memory models. Initial codes, acquired readings and the chosen outcome only."""
import sys,os
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7j'/'src'))
from evaluate import *
from pairs import LAG,push
MAIN=['ff','fs','sf','ss']
EXTRA=['stable','perm','coin','rev','multi']
CONDITIONS=MAIN+EXTRA
TRAIN=MAIN+EXTRA[:2]
POLICY=['score','keep','fade','blend','single','organic','short','gate','cheap','random']
EXPERTS=['score','keep','fade','blend']
LABELS=POLICY+['wide','backoff']
H=128
N=96
TRAINSEED=1111307
TEST=[1123301,1124301,1125301]
BASE=['channel','outer','lag','seen','count']
RICH=BASE+['weight','first','first_positive','pbad','reverse','switch','slow','spread','age',
      'age_signal','first_shift','future_shift','JS','entropy','gain1','variance','q0','q1','change','slow_change',
      'pbad2','kslow','kbad','kfirst','kvol']
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-50,50)))
def ratio(den,num,default=.5):
    return np.divide(num,den,out=np.full_like(den,default,dtype=float),where=den>0)
def expected(pref,c,k,q):
    # Forecast the 8 x 8 joint distribution of the prospective touch and feedback.
    t=np.arange(len(k))
    fail=q[t,k,None]
    rev=q[t,2+k,None]
    good=1-fail
    x=pref[k,c]
    return good*x[:,0]+(fail-rev)*x[:,1]+rev*x[:,2]
def predict(x,b):
    if len(x)==0:return np.empty(0)
    return x[:,:len(b)-1]@b[1:]+b[0]
def fit(x,y,width):
    x=x[:,:width]
    scale=x.std(0)
    scale[scale<1.e-10]=1.
    mu=x.mean(0)
    z=(x-mu)/scale
    beta=np.linalg.solve(z.T@z+.03*len(z)*np.eye(width),z.T@(y-y.mean()))/scale
    return np.r_[y.mean()-beta@mu,beta]
class Twin:
    def __init__(self,tab,n,pols):
        self.tab=tab
        self.n=n*len(pols)
        self.ix=np.arange(self.n)
        self.p=np.repeat(pols,n)
        self.fixed=np.full(self.n,-1.)
        self.fixed[self.p=='keep']=0.
        self.fixed[np.isin(self.p,['fade','cheap'])]=1.
        self.fixed[self.p=='blend']=.5
        self.engine=Filter(tab,self.n,['memory','recent'])
        self.score=np.zeros(self.n)
        self.slot=slots(tab)
        self.val=voi(tab)
        self.pref=np.empty((2,4,3,64))
        for k in range(2):
            x=tab.lib.like[:,:8,8] if k==0 else tab.lib.like[:,8,:8]
            self.pref[k]=x[...,[0,1+k,4+k]].reshape(4,64,3).transpose(0,2,1)
        self.marginal=self.pref.reshape(2,4,3,8,8).sum(4)
        np.testing.assert_allclose(self.marginal[:,:,0],self.marginal[:,:,1],rtol=0,atol=1e-12)
        np.testing.assert_allclose(self.marginal[:,:,0],self.marginal[:,:,2],rtol=0,atol=1e-12)
    def forecast(self):
        self.w=np.where(self.fixed<0,sigmoid(self.score),self.fixed)
        f=self.engine.predict()
        self.a=f[:self.n]
        self.b=f[self.n:]
        self.q=(1-self.w[:,None])*self.a+self.w[:,None]*self.b
        return self.q
    def advance(self,c,s,p,y):
        f=self.engine
        # The sole model score is assigned before either expert assimilates this observation.
        bin_y=(y[:,None]>=self.tab.lib.m.edges[c]).sum(1)
        likelihood=f.mix[c,s,p,bin_y]
        l0=np.einsum('ij,ij->i',f.dist[:self.n],likelihood)
        l1=np.einsum('ij,ij->i',f.dist[self.n:],likelihood)
        present=(s!=MISS)|(p!=MISS)
        assert not ((s!=MISS)&(p!=MISS)).any()
        # Known common marginal of paid bin cancels in the odds, but not in the reported score.
        k=(p!=MISS).astype(int)
        x=np.where(k==0,s,p)
        marg=self.marginal[k,c,0,np.minimum(7,x)]
        usable=present&(marg>0)
        if (present&~usable).any():
            # A bin absent from calibration cannot discriminate these experts.
            assert not likelihood[present&~usable].any()
        prob0=np.where(usable,l0/np.maximum(marg,1.e-30),1.)
        prob1=np.where(usable,l1/np.maximum(marg,1.e-30),1.)
        prob0=np.maximum(prob0,1.e-30)
        prob1=np.maximum(prob1,1.e-30)
        self.score=self.score*(511/512.)+np.log(prob1)-np.log(prob0)
        f.update(np.tile(c,2),np.tile(s,2),np.tile(p,2),np.tile(y,2))
        self.zero=present&~usable
        return prob0,prob1
    def features(self,rows,k,c,lag,seen,first,prior,elapsed):
        q=self.q[rows]
        a=self.a[rows]
        b=self.b[rows]
        t=np.arange(len(k))
        prob=q[t,k]
        rev=q[t,k+2]
        slow=ratio(q[:,6],q[:,7])
        slow0=ratio(a[:,6],a[:,7])
        slow1=ratio(b[:,6],b[:,7])
        pred0=expected(self.pref,c,k,a)
        pred1=expected(self.pref,c,k,b)
        midpoint=.5*(pred0+pred1)
        def kl(x):return (x*np.log(np.maximum(x,1e-30)/np.maximum(midpoint,1e-30))).sum(1)
        js=(kl(pred0)+kl(pred1))/2
        gain=self.val[k,c,np.clip(np.rint(256*(1-prob)),0,256).astype(int)]
        error=b[t,k]-a[t,k]
        return np.column_stack([k,(c==0)|(c==3),lag/66.,seen>0,np.log1p(seen),self.w[rows],
            first,first>0,prob,rev,q[:,6],slow,slow*(1-slow),np.log1p(elapsed),
            first*np.log1p(elapsed),prob-prior,b[t,4+k]-a[t,4+k],js,
            -(midpoint*np.log(np.maximum(midpoint,1e-30))).sum(1),gain,prob*(1-prob),
            a[t,k],b[t,k],np.abs(error),np.abs(slow1-slow0),prob*prob,k*slow,k*prob,k*first,k*slow*(1-slow)])
def choose(agent,codes,read,ids):
    q=agent.forecast()
    act,branch,rev,possible=task(agent.tab,codes,q,agent.slot)
    x=first_read(act,ids,read)
    pick=branch[agent.ix,x]
    c=codes[agent.ix,pick]
    return act,pick,c,x,rev,possible
class Schedule:
    def __init__(self,a,coefs):
        m=a.n
        self.r=a.ix
        self.coefs=coefs
        self.age=np.zeros((m,2),int)
        self.past=np.zeros(m,int)
        self.since=np.full(m,-300)
        self.target=np.zeros(m,int)
        self.c=np.zeros(m,int)
        self.pending=np.zeros(m,bool)
        self.seen=np.zeros(m,int)
        self.first=np.zeros(m)
        self.prior=np.zeros(m)
        self.cheap=a.p=='cheap'
        self.full=np.isin(a.p,EXPERTS)
        self.random=a.p=='random'
        self.gate=a.p=='gate'
        self.short=a.p=='short'
        self.organic=a.p=='organic'
    def assign(self,a,t,c,eligible,coin):
        who=a.q[:,10:12]
        k=who.argmax(1)
        anchor=(~self.cheap)&eligible&(t-self.since>=256)&(who[self.r,k]>.5)&(self.age[self.r,k]>=96)&a.tab.lib.high[k,c]
        u=np.flatnonzero(anchor)
        self.new=u
        self.since[u]=t
        self.pending[u]=True
        self.seen[u]=0
        self.target[u]=k[u]
        self.c[u]=c[u]
        self.past[u]=self.age[u,k[u]]
        self.prior[u]=a.q[u,k[u]]
        elapsed=t-self.since
        due=self.pending&eligible&(c==self.c)&(elapsed>=LAG)&(elapsed<=LAG+48)
        self.pending[due|(elapsed>LAG+48)]=False
        self.due=ix=np.flatnonzero(due)
        self.x=None
        take=self.full|(self.random&coin)|(self.organic&(self.seen==0))
        if len(ix):
            self.x=a.features(ix,self.target[ix],c[ix],elapsed[ix],self.seen[ix],self.first[ix],self.prior[ix],self.past[ix])
            if self.coefs is not None:
                for flag,name in [(self.gate,'gate'),(self.short,'short')]:
                    on=flag[ix]
                    if on.any():take[ix[on]]=predict(self.x[on],self.coefs[name])>0
        req=np.where(anchor|(due&take),self.target,-1)
        if self.cheap.any():
            z=self.cheap
            req[z]=need(a.q[z],c[z],a.val,eligible[z],np.zeros(z.sum(),bool))
        return req,anchor,due
    def observe(self,a,c,s,p,y):
        u=self.new
        if len(u):
            k=self.target[u]
            touch=np.where(k==0,s[u],p[u])
            by=(y[u,None]>=a.tab.lib.m.edges[c[u]]).sum(1)
            z=a.pref[k,c[u],:,8*touch+by]
            self.first[u]=np.clip(np.log(np.maximum(1.e-30,z[:,0]))-np.log(np.maximum(1.e-30,z[:,1])),-6,6)
        got=np.column_stack([s!=MISS,p!=MISS])
        self.age=np.where(got,0,self.age+1)
        self.seen+=got[self.r,self.target]
        self.seen[u]=0
