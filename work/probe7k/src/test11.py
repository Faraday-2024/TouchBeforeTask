"""Held-out full episodes, prequential scores, paired continuations and a yoked budget."""
from continuation import *
def forecasts(logs,state,at,n,offset):
    z,loss=logs
    w=z[:,:,4].astype(float)
    part=loss.astype(float)
    t=np.arange(T)[:,None]
    after=t>=at
    cnt=after.sum(0)
    out=[]
    for i,name in enumerate(EXPERTS):
        a0=z[:-32,:,:2].astype(float)
        b0=z[:-32,:,2:4].astype(float)
        prob=[z[:-32,:,5:7],a0,b0,.5*(a0+b0)][i].astype(float)
        brier=((prob-state[32:])**2).sum(2)
        costs=part[:,:,i]
        values=dict(logloss=costs.sum(0),late_log=(costs*after).sum(0),
             brier=brier.mean(0),late=(brier*after[:-32]).sum(0)/(cnt-32),
             tail=brier[-512:].mean(0),start_weight=w[:512].mean(0),
             end_weight=w[-512:].mean(0),strong=(w[-512:].mean(0)>.75),
             anystrong=(w>.75).any(0),min_weight=w.min(0),max_weight=w.max(0))
        for h,c in enumerate(CONDITIONS):
            sl=slice(h*n,(h+1)*n)
            out.extend(record({k:v[sl] for k,v in values.items()},c,name,offset))
    return out
def evaluate_paths(tab,mem,read,y,state,at,path,stats,n,offset,pols,wide=None):
    series=score(path,tab,mem,read,y,state,n,offset,pols,CONDITIONS)
    t=np.arange(T)[:,None]
    j=np.arange(len(mem[0]))
    for i,name in enumerate(pols):
        hist=path[:,i]
        a,pick,audit=hist[...,0],hist[...,1],hist[...,2]
        fee=PRICE*((a>0).astype(int)+(audit>=0))
        loss=y[t,j,pick]-y.min(2)+fee
        post=(loss*(t>=at)).sum(0)/(T-at)
        for z in range(len(j)):
            v=series[i*len(j)+z]
            assert int(v['rep'])==offset+z%n
            c=v['case']
            values=stats[i,z] if stats is not None else np.full(9,-1.)
            wt,slow,peak,count,offers,taken,natural,paid_natural,zero=values
            if wide is not None:
                count,taken,moved=[float(k[z]) for k in wide]
            else:moved=-1.
            end_slow=(c[1]=='s') if c in MAIN else (c=='rev' or (c=='multi' and z%2==0))
            meaningful=c in MAIN+['rev','multi'] and name!='backoff'
            v.update(boundary=int(at[z]),after=post[z],weight=wt,slow=slow,peak=peak,
               report=int(peak>.9) if peak>=0 else -1,
               right=int((slow-.5)*(1 if end_slow else -1)>0) if meaningful else -1,
               anchors=int(count),offers=int(offers),second=int(taken),natural=int(natural),
               paid_natural=int(paid_natural),zero=int(zero),moved=int(moved))
            if name not in ['cheap','backoff']:
                assert v['anchors']+v['second']==v['review']
    return series
def experiment(check):
    if not check:assert not Path('results/test.csv').exists()
    lib,_,raw,scale=load()
    tab=Tables(lib)
    coef=coefficients()
    all_paths=[];all_pred=[];all_test=[]
    n=N//len(TEST)
    print(clock(),'Test',sys.version,np.__version__,flush=True)
    for i,seed in enumerate(TEST):
        off=i*n
        mem,read,y,state,at=build(tab,raw,scale,n,seed)
        hist,stats,first,rec,logs=run(tab,mem,read,y,seed,POLICY,coef)
        print(clock(),seed,'behaviour and forecasts',len(mem[0])*len(POLICY),flush=True)
        all_pred+=forecasts(logs,state,at,n,off)
        del logs
        for a,b in [(0,1),(2,3)]:
            sub=np.arange(n)+a*n
            same=np.arange(T)[:,None]<at[sub]
            # A shared random exploration policy can draw different action coins by case.
            for pi,p in enumerate(POLICY):
                if p=='random':continue
                np.testing.assert_array_equal(hist[:,pi,sub][same],hist[:,pi,sub+n][same])
        all_paths+=evaluate_paths(tab,mem,read,y,state,at,hist,stats,n,off,POLICY)
        original=hist[:,POLICY.index('gate'),:,2]
        shifted,moved,gap,delay=push(tab,mem,first,original)
        counts=((first>=0).sum(0),((original>=0)&(first<0)).sum(0),moved)
        actual=hist[:,POLICY.index('random')].copy()
        del hist,original
        all_test+=fork(tab,mem,read,y,actual,rec,CONDITIONS,n,off)
        print(clock(),seed,len(rec[0]),'replayed forks, same-code budgets checked',flush=True)
        del actual,rec
        late,stats,_,_,_=run(tab,mem,read,y,seed,['wide'],planned=shifted)
        all_paths+=evaluate_paths(tab,mem,read,y,state,at,late,stats,n,off,['wide'],counts)
        del late
        h=old_run(tab,mem,read,y,pols=['backoff'])
        old=h[:,:,:,[0,1,2,7,8,8]].astype(np.int8)
        old[...,5]=np.where(old[...,2]>=0,read[np.arange(T)[:,None,None],np.arange(len(mem[0])),old[...,1],old[...,2]],MISS)
        all_paths+=evaluate_paths(tab,mem,read,y,state,at,old,None,n,off,['backoff'])
        del h,old
        print(clock(),seed,'complete',flush=True)
    table('series',all_paths,check)
    table('forecasts',all_pred,check)
    table('test',all_test,check)
if __name__=='__main__':run_once('test',lambda:experiment('--verify' in sys.argv))
