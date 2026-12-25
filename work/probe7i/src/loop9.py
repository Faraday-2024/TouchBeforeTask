"""Closed loop on external objects. Secondary decisions can only use the prefix."""
from fork9 import *
ALL=ARMS+['random']

class Coupled:
    def __init__(self,tab,n,pols,models):
        self.models=models
        self.tab=tab
        self.n=n
        # Existing code supplies the conventional controls and the exploration path.
        self.old=Policy(tab,n,[p if p in ['joint','map','grid','fixed32','backoff','random'] else 'joint' for p in pols],None)
        self.a=Joint(tab,self.old.base,n,gate(),shadows=False)
        np.testing.assert_array_equal(self.a.local,self.a.idx)
        self.p=np.repeat(pols,n)
        self.managed=np.isin(self.p,MESH+['empty','count','learn','timer'])
        self.m=np.flatnonzero(self.managed)
        self.lookup=np.full(len(self.p),-1,int)
        self.lookup[self.m]=np.arange(len(self.m))
        self.z=Joint(tab,['joint'],len(self.m),gate(),shadows=False)
        self.target=np.zeros(len(self.p),int)
        self.since=np.full_like(self.target,-1000)
        self.done=np.ones(len(self.p),bool)
        self.permit=np.zeros_like(self.done)
        self.ratio=np.zeros(len(self.p))
        self.impact=np.zeros_like(self.ratio)
        self.review=np.zeros_like(self.target)
        self.task=np.zeros_like(self.target)
        self.age=np.zeros_like(self.target)
        self.timer=self.p=='timer'
        self.offer=np.isin(self.p,['offer_'+rule for rule in RULES])
        self.erase=np.isin(self.p,['offer_erase','wait_erase'])
        self.once=np.isin(self.p,['offer_first','wait_first'])
        self.conditional=np.isin(self.p,['offer_discord','wait_discord','empty','count','learn'])
        self.allrows=np.arange(len(self.p))
        self.samples=[]
    def withdraw(self,u):
        if len(u):
            for d,s in zip(belief(self.a),belief(self.z)):d[u]=s[self.lookup[u]]
    def schedule(self,t):
        age=t-self.since
        self.choose=age==DECIDE
        self.removed=self.choose&self.timer&(self.ratio<=0)
        self.withdraw(np.flatnonzero(self.removed))
        self.done|=self.choose&self.timer
        u=np.flatnonzero(self.choose)
        if len(u):
            x=feature(self.a.dist[u],self.z.dist[self.lookup[u]],self.target[u],
                 self.ratio[u],self.impact[u],self.task[u],self.review[u],self.age[u])
            allow=self.offer[u]|((self.p[u]=='empty')&(x[:,4]==0))
            for name in ['learn','count']:
                ix=np.flatnonzero(self.p[u]==name)
                if len(ix):allow[ix]=estimate(x[ix],self.models[name])[:,1]>0
            self.permit[u]=allow
    def propose(self,t,coin):
        a=self.a
        audit,buy,add,other=self.old.propose8(t,a,coin)
        idle=(audit<0)&(a.c<4)
        high=self.tab.lib.high[:,a.code].T
        wish=self.old.healthy[a.mem[:,0],a.mem[:,1]]
        k=(wish-1)%2
        diff=(wish>0)&((a.a==0)|(((a.a-1)%2)!=k))
        begin=self.managed&(t-self.since>=H)&idle&diff&high[self.allrows,k]
        self.begin=begin
        q=np.flatnonzero(begin)
        if len(q):
            for dest,src in zip(belief(self.z),belief(a)):dest[self.lookup[q]]=src[q]
        self.first_prior=a.dist[q]
        self.target[q]=k[q]
        self.since[q]=t
        self.done[q]=False
        self.permit[q]=False
        self.age[q]=0
        self.task[q]=0
        self.review[q]=0
        self.elapsed=t-self.since
        self.due=(~self.done)&(self.elapsed>=DECIDE)&(self.elapsed<H)
        second=self.due&self.permit&idle&high[self.allrows,self.target]
        self.second=second
        checks=begin|second
        audit[checks]=self.target[checks]
        add[checks]=True
        return audit,buy,add
    def observe(self,t,y,fb,add):
        a=self.a
        z=self.z
        m=self.m
        q=np.flatnonzero(self.begin)
        if len(q):self.ratio[q]=likelihood(self.tab,a.code[q],self.target[q],y[q],fb[q])
        direct=(a.c>=4)&((a.a-1)%2==self.target)
        review=a.audit==self.target
        evidence=direct|review
        pre=(self.elapsed>0)&(self.elapsed<DECIDE)
        self.task+=pre&direct
        self.review+=pre&review
        self.age=np.where(pre,np.where(evidence,0,self.age+1),self.age)
        # Replay only factual evidence, excluding precisely the newly purchased first reading.
        z.stage=3
        z.audit=np.where(self.begin[m],-1,a.audit[m])
        z.code=a.code[m]
        z.c=a.c[m]
        z.first=a.first[m]
        z.observe(np.where(self.begin[m],MISS,y[m]),fb[m])
        settled=evidence&self.due
        u=np.flatnonzero(settled)
        if len(u):
            v=pack_read(a,y)[u,self.target[u]]
            pos=likelihood(self.tab,a.code[u],self.target[u],v,fb[u])>0
            remove=self.erase[u]|((self.ratio[u]<=0)&(self.once[u]|(self.conditional[u]&pos)))
            self.removed[u]=remove
            self.done[u]=True
        d,ch,big,reset=self.old.update8(t,a,y,fb,add)
        if len(q):self.impact[q]=impact(self.tab,self.first_prior,a.dist[q],a.code[q],self.target[q],fb[q])
        self.withdraw(u[self.removed[u]])
        return d,ch,big,reset,settled

def closed(tab,mem,read,feedback,models,seed,pols=ALL):
    n=mem.shape[1]
    s=Coupled(tab,n,pols,models)
    a=s.a
    j=np.tile(np.arange(n),len(pols))
    rng=np.random.default_rng(seed+1763)
    trace=np.empty((len(mem),len(j),20),np.int16)
    for t in range(len(mem)):
        s.schedule(t)
        act=a.request(mem[t,j])
        x=first_read(act,j,read[t])
        pick=a.select(x)
        audit,buy,add=s.propose(t,rng.integers(3,size=n))
        y=np.full(len(j),MISS,int)
        u=np.flatnonzero(audit>=0)
        y[u]=read[t,j[u],pick[u],audit[u]]
        d,ch,big,reset,settled=s.observe(t,y,feedback[t,j,pick],add)
        trace[t]=np.column_stack([act,pick,audit,buy,add,s.old.age,a.reverse,x,d,ch,big,reset,
             s.begin,s.choose,s.permit&s.choose,s.second,settled,s.removed,s.target])
    rec=tuple(np.concatenate(items) for items in zip(*s.old.records)) if s.old.records else ()
    return trace.reshape(len(mem),len(pols),n,-1),rec

def models():
    result={name:array([r for r in read('models') if r['model']==name],LABELS) for name in ['learn','count']}
    for name,size in [('learn',len(RICH)),('count',len(SIMPLE))]:assert result[name].shape==(size+1,3)
    return result

def evaluate_full(views,tab,log,offset):
    out=[]
    for c,sl,w,ev in views:
        h=log[:,:,sl]
        rr=evaluate(w,tab.lib.m,c,ev,h[...,:13],ALL)
        for row in rr:
            p,j=row['policy'],row['rep']
            a=h[:,ALL.index(p),j]
            begin,choose,permit,second,settled,removed,channel=a[:,13:].T
            if p in MESH+['empty','count','learn','timer']:
                assert row['add']==int(begin.sum()+second.sum())
                assert np.all(np.diff(np.flatnonzero(begin))>=H)
                assert np.array_equal(choose[DECIDE:],begin[:-DECIDE])
                assert np.all(second<=settled)
                assert second.sum()<=permit.sum()<=choose.sum()
                if p!='timer':assert np.all(removed<=settled)
                if p.startswith('wait') or p=='timer':assert second.sum()==0
                if p.endswith('keep'):assert not removed.any()
            row['rep']+=offset
            row.update(first9=int(begin.sum()),decision9=int(choose.sum()),authorized=int(permit.sum()),
                       paid=int(second.sum()),natural=int((settled-second).sum()),discard=int(removed.sum()),
                       no_pair=int(choose.sum()-settled.sum()) if p!='timer' else 0)
        out.extend(rr)
    return out

def main():
    assert not Path('results/series.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    fit=models()
    data=[]
    ztest=[]
    for b,seed in enumerate(TESTING):
        w,views=make_world(te,lib,scale,seed,MAIN+SHIFT,8)
        h,rec=closed(tab,w.obs[...,0],w.read,w.feedback,fit,seed)
        d=evaluate_full(views,tab,h,8*b)
        data+=d
        print(stamp(),seed,'full',len(d),'episodes, charges checked',flush=True)
        z=windows(tab,w,h[:,ALL.index('random')],rec,8,MAIN+SHIFT,8*b)
        ztest+=z
        del h,w,views,rec
        print(stamp(),seed,len(z),'complete fork histories',flush=True)
    save('series',data)
    save('test',ztest)
    print(stamp(),len(data),'closed-loop,',len(ztest),'four-arm windows',flush=True)
if __name__=='__main__':execute('closed9',main)

