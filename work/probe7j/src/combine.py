"""New independent rate histories. Combine an endogenous reassessment with a two-reading schedule."""
from doubt import *
from pairs import LAG
import doubt
doubt.SEED=1098107
def run(tab,mem,read,y,exposed):
    n=mem.shape[1]
    f=Filter(tab,n,POLS)
    gate0=Test(f,n)
    ids=np.tile(np.arange(n),len(POLS))
    r=np.arange(len(ids))
    free=slots(tab)
    val=voi(tab)
    path=np.empty((T,len(r),7),np.int8)
    forecasts=np.empty((T,len(r),3),np.float32)
    high=tab.lib.high.argmax(0)
    assert (tab.lib.high.sum(0)==1).all()
    age=np.zeros((len(r),2),int)
    since=np.full(len(r),-300)
    target=np.zeros(len(r),int)
    original=np.zeros(len(r),int)
    active=np.zeros(len(r),bool)
    for t in range(T):
        x0=mem[t,ids]
        q=f.predict()
        forecasts[t,:,:2]=q[:,4:6]
        forecasts[t,:,2]=np.divide(q[:,7],q[:,6],out=np.full(len(r),.5),where=q[:,6]>0)
        a,branch,rev,eligible=task(tab,x0,q,free)
        x=first_read(a,ids,read[t])
        pick=branch[r,x]
        code=x0[r,pick]
        if exposed is None:req=need(q,code,val,eligible,np.zeros(len(r),bool))
        else:
            who=q[:,10:12]
            k=who.argmax(1)
            anchor=eligible&(t-since>=256)&(who[r,k]>.5)&(age[r,k]>=96)&tab.lib.high[k,code]
            active[anchor]=True
            since[anchor]=t
            target[anchor]=k[anchor]
            original[anchor]=code[anchor]
            follow=active&eligible&(code==original)&(t-since>=LAG)&(t-since<=LAG+48)
            req=np.where(anchor|follow,target,-1)
            active[follow|(t-since>LAG+48)]=False
        extra=shutter(read[t],ids,pick,req)
        s,p=direct(a,pick,x,req,extra)
        age=np.where(np.column_stack([s!=MISS,p!=MISS]),0,age+1)
        f.update(code,s,p,y[t,ids,pick])
        flags=gate0.apply(f)
        path[t]=np.column_stack([a,pick,req,rev,x,extra,flags])
    np.testing.assert_allclose(f.dist.sum(1),1.,rtol=0,atol=1.e-10)
    return path.reshape(T,len(POLS),n,7),forecasts.reshape(T,len(POLS),n,3)
def experiment(tab,raw,scale):
    mem,read,y,state,start,coins=worlds(tab,raw,scale)
    out=[]
    n=COUNT
    t=np.arange(T)[:,None]
    j=np.arange(len(start))
    for mode,bonus in [('own',None),('pair',True)]:
        path,fc=run(tab,mem,read,y,bonus)
        after=t>=start
        for i,a in enumerate(POLS):
            for u0,u1 in [(0,n),(2*n,3*n)]:
                x0=np.arange(n)+u0
                x1=np.arange(n)+u1
                same=~after[:,x0]
                np.testing.assert_array_equal(path[:,i,x0][same],path[:,i,x1][same])
                np.testing.assert_array_equal(fc[:,i,x0][same],fc[:,i,x1][same])
            act,pick,audit,rev,x,extra,alert=path[:,i].transpose(2,0,1)
            task0=act>0
            paid=audit>=0
            np.testing.assert_array_equal(x,np.where(task0,read[t,j,(act>2).astype(int),(act-1)%2],MISS))
            np.testing.assert_array_equal(extra,np.where(paid,read[t,j,pick,audit],MISS))
            mis=(rev>0)&(pick!=normal_choice(tab.lib.m,mem,act,x))
            reg=y[t,j,pick]-y.min(2)
            fee=PRICE*(task0.astype(int)+paid)
            cost=reg+fee
            slow=fc[-512:,i,:,2].astype(float).mean(0)
            forecast=((fc[:-32,i,:,:2].astype(float)-state[32:])**2).sum(2)
            truth=np.repeat([s[1]=='s' for s in TYPES],n)
            d=dict(at=start,loss=cost.mean(0),after=(cost*after).sum(0)/after.sum(0),
                 fee=fee.mean(0),regret=reg.mean(0),task=task0.sum(0),review=paid.sum(0),
                 report=alert.any(0),before=(alert&~after).any(0),response=(alert&after).any(0),
                 anymis=mis.any(0),right=np.where(truth,slow>.5,slow<.5),slow=slow,
                 future=(forecast*after[:-32]).sum(0)/after[:-32].sum(0))
            for h,name in enumerate(TYPES):
                sl=slice(h*n,h*n+n)
                out+=list(record({k:v[sl] for k,v in d.items()},mode+'_'+name,a,0))
        print(clock(),mode,'paired prefixes, paid readings, outcomes checked.',flush=True)
        del path,fc
    return out

def stats(raw,check):
    data=index(raw,POLS,COUNT,[m+'_'+t for m in ['own','pair'] for t in TYPES])
    s=[]
    contrasts=[]
    w=weights(COUNT,1099207)
    for group,cases in [('all',TYPES),('same',['ff','ss']),('swap',['fs','sf']),('fs',['fs']),('sf',['sf'])]:
        values={}
        for m in ['own','pair']:
            for a in POLS:
                d=[data[m+'_'+t,a] for t in cases]
                v=values[m+'_'+a]={k:np.mean([x[k] for x in d],axis=0) for k in d[0]}
                np.testing.assert_allclose(v['fee'],PRICE*(v['task']+v['review'])/T,rtol=0,atol=1e-12)
                np.testing.assert_allclose(v['loss'],v['fee']+v['regret'],rtol=0,atol=1e-12)
        for channel,ids in [('',np.arange(COUNT)),('_slide',np.arange(0,COUNT,2)),('_press',np.arange(1,COUNT,2))]:
            boot=w if not channel else weights(len(ids),1099207)
            for a,v in values.items():
                s.append(dict(group=group+channel,policy=a,**{k:arr[ids].mean() if not (k=='right' and a.endswith('_equal')) else '' for k,arr in v.items()}))
            for f in ['loss','after','fee','regret','review','future','right','anymis']:
                val={a:v[f][ids] for a,v in values.items()}
                def gain(a,b):
                    return (val[b]-val[a])*(-1 if f=='right' else 1)
                for a,b in [('pair_recent',p) for p in val if p!='pair_recent']+[('pair_memory','own_memory'),('own_recent','own_memory')]:
                    if f=='right' and 'equal' in b:continue
                    contrasts.append(dict(group=group+channel,policy=a,ref=b,metric=f,**ci(gain(a,b),boot)))
                z=gain('pair_recent','pair_memory')-gain('own_recent','own_memory')
                contrasts.append(dict(group=group+channel,policy='interaction',ref='cross',metric=f,**ci(z,boot)))
    table('combine_summary',s,check,'diagnostics')
    table('combine_paired',contrasts,check,'diagnostics')
def main():
    check='--verify' in sys.argv
    if not check:assert not Path('diagnostics/combine.csv').exists()
    lib,_,te,scale=load()
    print(clock(),'Combined trial',doubt.SEED,flush=True)
    raw=experiment(Tables(lib),te,scale)
    table('combine',raw,check,'diagnostics')
    stats(raw,check)
if __name__=='__main__':run_once('combined',main)
