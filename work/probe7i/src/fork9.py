"""07I shared primitives. A decision on day +33 sees only history up to +32."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7h'/'src'))
from trial8 import *
from trial8 import BASE as MAIN,EXTRA as SHIFT,roll as explore
from schedule7g import run as previous
from scoring7e import read,resamples,groups
from collections import defaultdict
import io

TRAINING=[911813,912813,913813]
TESTING=[921719,922719,923719,924719,925719]
RECOVERY=[941501,942501,943501,944501]
CATS=['stay','instant','jitter','relapse']
SIMPLE=['channel','ordinary','review','age','any_pair']
RICH=SIMPLE+['first_positive','log_ratio','first_impact','normal','reverse','independent',
    'noise','signed_abs','p_normal','p_reverse','shadow_shift','normal2','first_normal','first_reverse']
LABELS=['change','gain','gain_keep']
LOCAL=['wait_keep','wait_erase','offer_keep','offer_erase']
RULES=['keep','erase','first','discord']
ARMS=['joint','map','grid','backoff','fixed32','wait_keep','wait_erase','wait_first','wait_discord',
    'offer_keep','offer_erase','offer_first','offer_discord','timer','empty','count','learn']
MESH=[a+'_'+b for a in ['wait','offer'] for b in RULES]
HORIZON=128
DECIDE=33
PRICE0=.08
assert PRICE==PRICE0 and H==HORIZON
def belief(a):return (a.b,a.h,a.dist)
def pack_read(a,y):
    s=np.where(a.audit==0,y,np.where((a.c>=4)&(a.c<36),a.first,MISS))
    p=np.where(a.audit==1,y,np.where(a.c>=36,a.first,MISS))
    return np.column_stack([s,p])
def likelihood(tab,code,ch,x,fb):
    z=(fb[:,None]>=tab.lib.m.edges[code]).sum(1)
    s=np.where(ch==0,x,MISS)
    p=np.where(ch==1,x,MISS)
    ll=tab.mix[code,s,p,z]
    positive=ll[:,0]
    negative=ll[np.arange(len(ch)),2+5*ch]
    return np.log(np.maximum(positive,1e-30))-np.log(np.maximum(negative,1e-30))

def feature(dist,shadow,k,logratio,impact0,ordinary,reviewed,age):
    ix=np.arange(len(k))
    g=dist[:,2:].reshape(-1,2,5)[ix,k]
    a=1-g.sum(1)
    b=g@LEVELS
    positive=logratio>0
    delta=(shadow[:,2:].reshape(-1,2,5)[ix,k]-g)@(1+LEVELS)
    return np.column_stack([k,np.log1p(ordinary),np.log1p(reviewed),age/32,
                 ordinary+reviewed>0,positive,np.clip(logratio,-6,6),impact0,a,b,1-a-b,
                 dist[:,1],np.abs(a-b),k*a,k*b,delta,a*a,positive*a,positive*b])

def solve(x,y):
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-9]=1.
    z=(x-mu)/sd
    coef=np.linalg.solve(z.T@z/len(z)+.03*np.eye(z.shape[1]),z.T@(y-y.mean(0))/len(z))
    raw=coef/sd[:,None]
    return np.vstack([y.mean(0)-mu@raw,raw])
def estimate(x,model):
    v=x[:,:len(model)-1]@model[1:]+model[0]
    v[:,0]=np.clip(v[:,0],0,1)
    return v
def model_fit(rows):
    y=array(rows,LABELS)
    models={}
    coeff=[]
    for name,names in [('count',SIMPLE),('learn',RICH)]:
        reg=models[name]=solve(array(rows,names),y)
        for f,values in zip(['intercept']+names,reg):
            coeff.append(dict(model=name,feature=f,**dict(zip(LABELS,values))))
    return models,coeff

def branches(tab,w,h,rec,restore=None,expire=None):
    # Arm order: no offer/keep, no offer/drop at next pair; offer/keep, offer/drop at next pair.
    at,j,k,chosen,_,b,h6,d12,code,first=rec
    n=len(j)
    r=np.arange(4*n)
    row=r%n
    arm=r//n
    base=r[:n]
    if restore is None:restore=np.full(n,H)
    if expire is None:expire=np.full(n,H)
    a=Joint(tab,['joint'],len(r),gate(),shadows=False)
    z=Joint(tab,['joint'],2*n,gate(),shadows=False)
    zrows=np.flatnonzero((arm%2)==1)
    for agent,index in [(a,row),(z,row[zrows])]:
        for dst,src in zip(belief(agent),[b,h6,d12]):dst[:]=src[index]
        prob=agent.h[:,1:3]+agent.h[:,4:6]
        agent.previous=np.where(prob.max(1)>.5,prob.argmax(1),-1)
        agent.stage=3
        agent.code=code[index]
        agent.c=agent.code.copy()
        agent.first=first[index]
    js=j[row]
    ch=k[row]
    t=at[row]
    step=0
    act=h[t,js,0]
    pick=h[t,js,1]
    assert np.all((act==0)|((act-1)%2!=ch))
    assert np.all(a.code==w.obs[t,js,pick,0])
    def reveal(u,side,signal):
        old=w.read[t[u],js[u],side,signal]
        restored=(signal==ch[u])&(step>=restore[row[u]])&(step<expire[row[u]])
        return np.where(restored,w.obs[t[u],js[u],side,signal+1],old)
    y=reveal(r,pick,ch)
    a.audit=ch.copy()
    fb=w.feedback[t,js,pick]
    ratio=likelihood(tab,code,k,y[:n],fb[:n])
    a.observe(y,fb)
    z.audit=np.full(2*n,-1,int)
    z.observe(np.full(2*n,MISS,int),fb[zrows])
    delta=impact(tab,d12,a.dist[:n],code,k,fb[:n])
    fee=PRICE*((act>0).astype(int)+1)
    cost=w.y[t,js,pick]-w.y[t,js].min(1)+fee
    seen=np.full(4*n,-1,int)
    paid=np.zeros(4*n,bool)
    supports=np.zeros(4*n,bool)
    ordinary=np.zeros(n,int)
    review=np.zeros(n,int)
    age=np.zeros(n,int)
    picks=np.empty((H,4*n),np.int8)
    picks[0]=pick
    verify=np.flatnonzero((chosen==1)&(restore>=H))
    if len(verify):np.testing.assert_array_equal(h[at[verify],j[verify],2],k[verify])
    for step in range(1,H):
        if step==DECIDE:
            features0=feature(a.dist[:n],z.dist[:n],k,ratio,delta,ordinary,review,age)
            for s in range(1,4):np.testing.assert_array_equal(a.dist[:n],a.dist[s*n:(s+1)*n])
        t=at[row]+step
        act=a.request(w.obs[t,js,:,0])
        task=act>0
        x=np.full(len(r),MISS,int)
        x[task]=reveal(task,(act[task]>2).astype(int),(act[task]-1)%2)
        pick=a.select(x)
        picks[step]=pick
        audit,buy=a.review()
        direct=(a.c>=4)&((act-1)%2==ch)
        old=audit==ch
        free=(audit<0)&(a.c<4)&tab.lib.high[ch,a.code]
        due=(step>=DECIDE)&(seen<0)
        add=due&(arm>=2)&free
        audit[add]=ch[add]
        ok=audit>=0
        y=np.full(len(r),MISS,int)
        y[ok]=reveal(ok,pick[ok],audit[ok])
        fb=w.feedback[t,js,pick]
        if step<DECIDE:
            ordinary+=direct[:n]
            review+=old[:n]
            age=np.where((direct|old)[:n],0,age+1)
        verify_now=due&(direct|old|add)
        seen[verify_now]=step
        paid|=add
        if verify_now.any():
            u=np.flatnonzero(verify_now)
            val=pack_read(a,y)[u,ch[u]]
            supports[u]=likelihood(tab,a.code[u],ch[u],val,fb[u])>0
        if len(verify):
            v=verify
            trace=np.column_stack([act[v],pick[v],audit[v],buy[v],a.reverse[v],x[v]])
            np.testing.assert_array_equal(h[t[v],js[v]][:,[0,1,2,3,7,8]],trace)
        bill=PRICE*(task.astype(int)+ok)
        fee+=bill
        cost+=w.y[t,js,pick]-w.y[t,js].min(1)+bill
        if (seen[zrows]<0).any() or verify_now.any():
            z.stage=3
            z.code=a.code[zrows]
            z.c=a.c[zrows]
            z.first=x[zrows]
            z.audit=audit[zrows]
            z.observe(y[zrows],fb[zrows])
        a.observe(y,fb)
        if step>=DECIDE:
            # Withdrawal changes only subsequent actions, never the evidence that triggered it.
            open0=np.flatnonzero((seen[zrows]<0)|verify_now[zrows])
            u=zrows[open0]
            if len(u):
                for v in [act,pick,audit,x,y,cost]:
                    if not np.array_equal(v[u],v[u-n]):raise AssertionError('different pre-revision histories')
            pos=np.flatnonzero(verify_now[zrows])
            if len(pos):
                for dest,src in zip(belief(a),belief(z)):dest[zrows[pos]]=src[pos]
    out={f:features0[:,i] for i,f in enumerate(RICH)}
    for i,name in enumerate(LOCAL):
        sl=slice(i*n,(i+1)*n)
        out[name]=cost[sl]
        out[name+'_fee']=fee[sl]
    for i,p in [(0,'wait'),(2,'offer')]:
        sl=slice(i*n,(i+1)*n)
        sl2=slice((i+1)*n,(i+2)*n)
        for a0 in [seen,paid,supports]:np.testing.assert_array_equal(a0[sl],a0[sl2])
        out[p+'_at']=seen[sl]
        out[p+'_pos']=supports[sl]
        out[p+'_paid']=paid[sl]
        discard=(ratio<=0)&supports[sl]
        out[p+'_discard']=discard
        out[p+'_first']=np.where((ratio<=0)&(seen[sl]>=0),cost[sl2],cost[sl])
        out[p+'_discord']=np.where(discard,cost[sl2],cost[sl])
        out[p+'_discord_fee']=np.where(discard,fee[sl2],fee[sl])
        selected=base+i*n+n*discard
        if i==0:original=picks[:,selected]
        else:out['changed_steps']=(picks[:,selected]!=original).sum(0)
    out['change']=out['changed_steps']>0
    out['gain']=out['wait_discord']-out['offer_discord']
    out['gain_keep']=out['wait_keep']-out['offer_keep']
    out['interaction']=out['gain']-out['gain_keep']
    out['at']=at
    out['assigned']=chosen
    assert not out['wait_paid'].any()
    assert not ((~out['offer_paid'])&(np.abs(out['gain'])>1e-11)).any()
    return out

def windows(tab,w,h,records,per,cases,offset):
    r=np.flatnonzero(records[0]+H<=T)
    rows=[]
    for i in range(0,len(r),160):
        rec=[v[r[i:i+160]] for v in records]
        d=branches(tab,w,h,rec)
        for u,j in enumerate(rec[1]):
            rows.append(dict(case=cases[j//per],rep=int(offset+j%per),
                **{f:float(v[u]) if v.dtype.kind=='f' else int(v[u]) for f,v in d.items()}))
    return rows

def fit_sample():
    assert not Path('results/train.csv').exists()
    lib,va,_,scale=load()
    tab=Tables(lib)
    rows=[]
    for i,seed in enumerate(TRAINING):
        w,_=make_world(va,lib,scale,seed,MAIN,16)
        log,records=explore(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        d=windows(tab,w,log[:,0],records,16,MAIN,16*i)
        rows+=d
        print(stamp(),seed,len(d),'complete windows, actual paths checked',flush=True)
    _,coef=model_fit(rows)
    save('train',rows)
    save('models',coef)
    print(stamp(),'Frozen model on',len(rows),'windows',flush=True)
if __name__=='__main__':execute('fit9',fit_sample)

