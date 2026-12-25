"""Temporal hypotheses. No true time line, other pads, undelivered bins or oracle label."""
import os,sys,io,csv,hashlib
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7g'/'src'))
from schedule7g import Tables,load,first_read,gate,Joint,PRICE,MISS,stamp,fixed_policy,T,World,normal_choice,run as old_run,np
from policy import response
from datetime import datetime
FAST=1/16
SLOW=1/128
MID=1/48
REL=np.array([.45,.45,.05,.05])
TYPE=np.array([0,1,2,4,5, 0,0,0,0,1,2,4,5, 0,0,0,0,1,2,4,5])
CORE=['memory','equal','fast','mid','slow','recent','quiet','long','legacy']
WATCH=['memory','equal','fast','mid','slow']
OLD=['joint','grid','map','backoff']
ARMS=CORE+['retime']+OLD
def origin():
    return np.r_[.40,.10*REL,np.tile(.125*REL,4)]
def maps(h1,h2):
    # Summary rows: abnormal now, reversed now, abnormal at +32, recurring, slow,
    # and channel-conditioned weighted life and its denominator.
    t=np.eye(21)
    out=np.zeros((21,12))
    for c in range(4):
        k=c%2
        out[1+c,k]=out[1+c,4+k]=1.
        out[1+c,2+k]=c>=2
        out[1+c,8+k]=64.
        out[1+c,10+k]=1.
        for off,h in [(5,h1),(13,h2)]:
            live=sum((1-2*h)**(2*d) for d in range(1,65))
            a=off+c
            b=a+4
            t[a,a]=t[b,b]=1-h
            t[a,b]=t[b,a]=h
            out[b,k]=1.
            out[b,2+k]=c>=2
            out[a,4+k]=.5*(1-(1-2*h)**32)
            out[b,4+k]=1-out[a,4+k]
            out[[a,b],6]=1
            out[[a,b],7]=off==13
            out[[a,b],8+k]=live
            out[[a,b],10+k]=1.
    return t,out
def voi(tab):
    # One-contact reduction in next-task Bayes risk, as if the other channel were healthy.
    m=tab.lib.m
    q=np.linspace(0,1,m.risk.shape[0])
    assert len(q)==257
    value=np.empty((2,4,len(q)))
    for k,c in np.ndindex(2,4):
        r=[m.risk[:,-1],m.risk[-1,:]][k]
        l=tab.lib.like[c,:8,8] if k==0 else tab.lib.like[c,8,:8]
        good=q[:,None]*l[...,0].reshape(1,-1)
        p=good+(1-q[:,None])*l[...,1+k].reshape(1,-1)
        post=np.divide(good,p,out=np.zeros_like(p),where=p>0)
        value[k,c]=r-(p*np.interp(post,q,r)).sum(1)
    assert value.min()>-1e-11
    return np.maximum(0,value)
def slots(tab):
    m=tab.lib.m
    normal=fixed_policy(m,m.pred)[0]
    # On these pairs, no task request wins even at the extreme sensor mappings.
    slot=(normal==0)&(tab.lib.actions==0).all(0)
    for k in range(2):
        z=m.pred.copy()
        z[k]=m.avg[:,None]
        assert not fixed_policy(m,z)[0][slot].any()
    return slot
class Filter:
    def __init__(self,tab,n,pols):
        self.tab=tab
        self.p=np.repeat(pols,n)
        self.idx=np.arange(len(self.p))
        self.dist=np.tile(origin(),(len(self.p),1))
        self.mix=tab.lib.like[...,TYPE]
        self.matrix,self.summary=maps(FAST,SLOW)
        self.flat=[]
        self.flatten=[]
        for key,h in [('fast',FAST),('slow',SLOW),('mid',MID)]:
            ix=np.flatnonzero(self.p==key)
            if len(ix):self.flat.append((ix,*maps(h,h)))
        for key,f in [('equal',1.),('recent',1/512)]:
            ix=np.flatnonzero(self.p==key)
            if len(ix):self.flatten.append((ix,f))
    def predict(self):
        pred=self.dist@self.summary
        for ix,_,mapping in self.flat:pred[ix]=self.dist[ix]@mapping
        return pred
    def update(self,code,s,p,fb):
        y=(fb[:,None]>=self.tab.lib.m.edges[code]).sum(1)
        w=self.dist*self.mix[code,s,p,y]
        den=w.sum(axis=1,keepdims=True)
        w=np.divide(w,den,out=self.dist.copy(),where=den>0)
        self.dist=w@self.matrix
        for ix,mat,_ in self.flat:self.dist[ix]=w[ix]@mat
        for ix,amt in self.flatten:
            v=self.dist[ix,5:].reshape(-1,2,2,4)
            # For each sensor and relation retain each expert's state conditional.
            weight=v.sum(2,keepdims=True)
            target=(1-amt)*weight+amt*weight.mean(1,keepdims=True)
            # No resurrection of a rate from true labels. Use a symmetric state if rounded to zero.
            unit=np.divide(v,weight,out=np.full_like(v,.5),where=weight>0)
            self.dist[ix,5:]=(unit*target).reshape(-1,16)
        assert np.isfinite(self.dist).all()
def task(tab,mem,pred,slot):
    m=tab.lib.m
    never=slot[mem[:,0],mem[:,1]]
    idx=np.flatnonzero(~never)
    act=np.zeros(len(mem),np.int8)
    branch=np.empty((len(mem),9),np.int8)
    branch[:,8]=m.avg[mem[:,1]]<m.avg[mem[:,0]]
    backward=np.zeros(len(mem),bool)
    act[idx],branch[idx],backward[idx],_=response(tab,mem[idx],1-pred[idx,:2],pred[idx,2:4])
    return act,branch,backward,never
def direct(act,choice,x,audit,extra):
    seen=(act>0)&((act>2)==choice)
    s=np.where(audit==0,extra,np.where(seen&(act%2==1),x,MISS))
    p=np.where(audit==1,extra,np.where(seen&(act%2==0),x,MISS))
    return s,p
def need(pred,codes,val,possible,fixed):
    # Expected duration conditional on which transducer could be unreliable.
    h=np.divide(pred[:,8:10],pred[:,10:12],out=np.zeros_like(pred[:,:2]),where=pred[:,10:12]>0)
    h[fixed]=64.
    q=np.clip(np.rint(256*(1-pred[:,:2])),0,256).astype(int)
    gain=val[np.arange(2),codes[:,None],q]*h
    return np.where(possible&(gain.max(1)>PRICE),gain.argmax(1),-1)
def shutter(read,j,pick,audit):
    extra=np.full(len(j),MISS,np.int8)
    ix=np.flatnonzero(audit>=0)
    extra[ix]=read[j[ix],pick[ix],audit[ix]]
    return extra
def interact(tab,mem,read,feedback,pols=CORE,forced=None,watch=True):
    steps,n=mem.shape[:2]
    observers=WATCH[1:] if watch else []
    assert not watch or pols[:1]==['memory']
    z=Filter(tab,n,pols+observers)
    val=voi(tab)
    slot=slots(tab)
    rc=np.arange(n*len(pols))
    env=rc%n
    legacy=np.flatnonzero(z.p[:len(rc)]=='legacy')
    if len(legacy):base=Joint(tab,['joint'],n,gate(),shadows=False)
    fixed=z.p[:len(rc)]=='long'
    quiet=z.p[:len(rc)]=='quiet'
    if watch:
        witness=np.r_[np.arange(n),np.arange(len(rc),len(z.p))]
        shared=np.r_[rc,np.tile(np.arange(n),len(observers))]
    path=np.empty((steps,len(rc),6),np.int8)
    fc=np.empty((steps,len(WATCH),n,6),np.float32) if watch else None
    for t in range(steps):
        xx=mem[t,env]
        full=z.predict()
        if watch:fc[t]=full[witness][:,[0,1,4,5,6,7]].reshape(len(WATCH),n,6)
        pred=full[:len(rc)]
        act,branch,reverse,eligible=task(tab,xx,pred,slot)
        x=first_read(act,env,read[t])
        pick=branch[rc,x]
        code=xx[rc,pick]
        if forced is not None:
            assert pols==['retime']
            audit=forced[t].copy()
            assert not ((audit>=0)&~eligible).any()
        else:
            audit=need(pred,code,val,eligible,fixed)
            audit[quiet]=-1
            if len(legacy):
                # Keep original review opportunities while daily choices use the temporal model.
                u=legacy
                base.request(xx[u])
                base.a=act[u]
                base.first=x[u]
                base.code=code[u]
                measured=(base.a>0)&((base.a>2)==pick[u])
                base.c=np.where(measured,4+32*((base.a-1)%2)+8*base.code+base.first,base.code)
                base.stage=2
                audit[u]=base.review()[0]
        y=shutter(read[t],env,pick,audit)
        fb=feedback[t,env,pick]
        if len(legacy):base.observe(y[legacy],fb[legacy])
        s,p=direct(act,pick,x,audit,y)
        if watch:z.update(code[shared],s[shared],p[shared],fb[shared])
        else:z.update(code,s,p,fb)
        path[t]=np.column_stack([act,pick,audit,reverse,x,y])
    np.testing.assert_allclose(z.dist.sum(1),1,rtol=0,atol=1e-10)
    return path.reshape(steps,len(pols),n,6),fc
def retime(tab,mem,audit,seed):
    rng=np.random.default_rng(seed)
    m=tab.lib.m
    use=slots(tab)[mem[...,0],mem[...,1]]
    assert not ((audit>=0)&~use).any()
    code=np.where(m.avg[mem[...,0]]<=m.avg[mem[...,1]],mem[...,0],mem[...,1])
    out=np.full_like(audit,-1)
    for j in range(mem.shape[1]):
        for c in range(4):
            ii=np.flatnonzero(use[:,j]&(code[:,j]==c))
            labels=audit[ii,j]
            out[ii,j]=rng.permutation(labels)
            assert np.array_equal(np.bincount(labels+1,minlength=3),np.bincount(out[ii,j]+1,minlength=3))
    return out
