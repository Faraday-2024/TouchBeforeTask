"""Environment and external scorer. Never hand agents episodes, change dates or identities."""
from learning import *
SEEDS=[1011701,1012701,1013701]
def both(name):return [name+'_'+k for k in 'sp']
MAIN=both('fast')+both('slow')
STATIC=['stable']+both('perm')
SWAP=both('fs')+both('sf')
RANDOM=both('coin')
REVERSE=both('rev')
CASES=MAIN+STATIC+SWAP+RANDOM+REVERSE
def clock():return datetime.now().astimezone().isoformat(timespec='seconds')
def table(filename,rows,check=False,sub='results'):
    path=Path(sub)/(filename+'.csv')
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    content=buf.getvalue().encode('utf8')
    if check:
        assert path.read_bytes()==content,filename
        print(clock(),'Matched',filename,len(rows),flush=True)
    else:
        with path.open('xb') as f:f.write(content)
        print(clock(),'Saved',filename,len(rows),flush=True)
def balanced(rng,n,steps,period):
    # A random positive composition of exactly half the tape for each state.
    q=(steps//2)//period
    assert 2*q*period==steps
    def lengths():
        x=rng.choice(steps//2-1,q-1,replace=False)+1
        return np.diff(np.r_[0,np.sort(x),steps//2])
    values=np.empty((steps,n),bool)
    for j in range(n):
        runs=np.column_stack([lengths(),lengths()]).reshape(-1)
        line=np.repeat(np.arange(q*2)%2,runs)
        values[:,j]=np.roll(line,rng.integers(steps))
    assert (values.sum(0)==steps//2).all()
    assert ((values!=np.roll(values,1,axis=0)).sum(0)==2*q).all()
    return values
def material(raw,tab,scale,n,seed,cases=CASES):
    m=tab.lib.m
    w=World(raw,m,scale,n,seed)
    mem=w.obs[...,0]
    rng=np.random.default_rng(seed+313)
    schedules={'fast':balanced(rng,n,T,12),'slow':balanced(rng,n,T,192),
        'stable':np.zeros((T,n),bool),'perm':np.ones((T,n),bool),
        'coin':rng.random((T,n))<.5}
    h=T//2
    for kind in ['fs','sf']:
        schedules[kind]=np.vstack([balanced(rng,n,h,12 if a=='f' else 192) for a in kind])
    schedules['rev']=schedules['slow']
    altered=[]
    for raw0 in [w.bad,w.obs[...,1:]]:
        v=np.empty_like(w.bad)
        for k in range(2):
            b=raw0[...,k]
            c=m.pk[k].cumsum(1)
            u=np.clip(1-c[mem,b]+m.pk[k,mem,b]*rng.random(b.shape),0,1)
            for code in range(4):
                sub=mem==code
                v[...,k][sub]=np.minimum(7,np.searchsorted(c[code],u[sub],side='right'))
        altered.append(v)
    tapes=[]
    truth=[]
    for label in cases:
        kind=label.split('_')[0]
        k=int(label.endswith('_p'))
        failed=schedules[kind]
        other=w.obs[...,1:].copy()
        other[...,k]=np.where(failed[...,None],altered[int(kind=='rev')][...,k],other[...,k])
        tapes.append(other)
        state=np.zeros((T,n,2),bool)
        state[...,k]=failed
        truth.append(state)
    ids=np.tile(np.arange(n),len(cases))
    return mem[:,ids],np.concatenate(tapes,axis=1),w.y[:,ids],np.concatenate(truth,axis=1)
def record(seq,case,policy,offset):
    for j in range(len(next(iter(seq.values())))):
        yield dict(case=case,policy=policy,rep=offset+j,
                   **{key:int(v[j]) if v.dtype.kind in 'biu' else float(v[j]) for key,v in seq.items()})
def forecast(fc,truth,n,offset,cases=CASES):
    out=[]
    for a,name in enumerate(WATCH):
        now=fc[:,a,:,:2].astype(float)
        future=fc[:,a,:,2:4].astype(float)
        sw=fc[:,a,:,4].astype(float)
        slow=fc[:,a,:,5].astype(float)
        weight=np.divide(slow,sw,out=np.full_like(slow,.5),where=sw>0)
        assert (now.min()>=0 and now.max()<=1 and future.min()>=0 and future.max()<=1)
        b0=((now-truth)**2).sum(2)
        b32=((future[:-32]-truth[32:])**2).sum(2)
        h=T//2
        onset=(sw>.9)
        fields=dict(now=b0[h:].mean(0),future=b32[h:].mean(0),whole=b32.mean(0),
             initial=b32[:h-32].mean(0),last=b32[-T//4:].mean(0),during=b32[h:h+384].mean(0),
             report=onset.any(0),reported_steps=onset.sum(0),chance=sw[-T//4:].mean(0),
             pslow=weight[-T//4:].mean(0),startslow=weight[h-T//4:h].mean(0),
             finalslow=weight[-1],end_switch=sw[-1])
        for i,c in enumerate(cases):
            sl=slice(n*i,n*(i+1))
            out.extend(record({k:v[sl] for k,v in fields.items()},c,name,offset))
    return out
def score(path,tab,mem,read,task_y,state,n,offset,pols,cases=CASES):
    out=[]
    m=tab.lib.m
    jj=np.arange(mem.shape[1])
    t=np.arange(len(mem))[:,None]
    isrev=np.repeat(np.array([c.startswith('rev') for c in cases]),n)
    lower=task_y.min(2)
    for i,name in enumerate(pols):
        act,pick,audit,reverse,x,y=path[:,i].transpose(2,0,1)
        k=(act-1)%2
        side=(act>2).astype(int)
        task=act>0
        review=audit>=0
        assert np.array_equal(np.where(task,read[t,jj,side,k],MISS),x)
        assert np.array_equal(np.where(review,read[t,jj,pick,audit],MISS),y)
        assert not (review&task&(side==pick)&(k==audit)).any()
        wrong=(reverse>0)&~(state[t,jj,k]&isrev)
        mis=wrong&(pick!=normal_choice(m,mem,act,x))
        s,p=direct(act,pick,x,audit,y)
        stale=np.zeros_like(task)
        for v in [s,p]:
            last=np.maximum.accumulate(np.where(v!=MISS,t,-1),axis=0)
            stale|=(t-last)>128
        reg=task_y[t,jj,pick]-lower
        fee=PRICE*(task.astype(int)+review)
        loss=reg+fee
        active=state.any(2)
        warm=(~active)&np.vstack([np.zeros((1,len(jj)),bool),active[:-1]])
        recent=np.maximum.accumulate(np.where(warm,t,-1000),axis=0)
        fresh=((t-recent)<32)&~active
        d=dict(loss=loss.mean(0),regret=reg.mean(0),fee=fee.mean(0),
          slide=(audit==0).sum(0),press=(audit==1).sum(0),task=task.sum(0),review=review.sum(0),
          mis=mis.sum(0),anymis=mis.any(0),stale=stale.sum(0),pick=pick.sum(0),
          bad=active.sum(0),badloss=(loss*active).sum(0),post=fresh.sum(0),postloss=(loss*fresh).sum(0),
          first=loss[:T//2].mean(0),second=loss[T//2:].mean(0),last=loss[-T//4:].mean(0))
        for u,case in enumerate(cases):
            sl=slice(u*n,u*n+n)
            out.extend(record({k:v[sl] for k,v in d.items()},case,name,offset))
    return out
def block(tab,raw,scale,n,seed,offset,cases=CASES):
    mem,read,y,state=material(raw,tab,scale,n,seed,cases)
    path,fc=interact(tab,mem,read,y)
    results=score(path,tab,mem,read,y,state,n,offset,CORE,cases)
    preds=forecast(fc,state,n,offset,cases)
    print(clock(),seed,'main policies',len(results),'and shared paths',len(preds),flush=True)
    order=retime(tab,mem,path[:,0,:,2],seed+601)
    del path,fc
    path,_=interact(tab,mem,read,y,pols=['retime'],forced=order,watch=False)
    results+=score(path,tab,mem,read,y,state,n,offset,['retime'],cases)
    del path
    h=old_run(tab,mem,read,y,pols=OLD)
    t=np.arange(T)[:,None,None]
    j=np.arange(len(mem[0]))
    old=h[:,:,:,[0,1,2,7,8,8]].astype(np.int8)
    old[...,5]=np.where(old[...,2]>=0,read[t,j,old[...,1],old[...,2]],MISS)
    results+=score(old,tab,mem,read,y,state,n,offset,OLD,cases)
    print(clock(),seed,'all',len(results),'paths, purchases and outcomes checked.',flush=True)
    return results,preds
def main():
    verify='--verify' in sys.argv
    if not verify:assert not Path('results/series.csv').exists()
    print(clock(),'Starting',sys.version,np.__version__,flush=True)
    lib,va,raw,scale=load()
    tab=Tables(lib)
    if '--smoke' in sys.argv:
        block(tab,va,scale,1,1001001,0,CASES[:2])
        return
    series=[]
    predictions=[]
    for i,seed in enumerate(SEEDS):
        res,p=block(tab,raw,scale,16,seed,i*16)
        series+=res
        predictions+=p
    table('series',series,verify)
    table('forecasts',predictions,verify)
def run_once(label,fn):
    lock=Path('results')/(label+'.lock')
    lock.touch(exist_ok=False)
    try:fn()
    finally:lock.unlink()
if __name__=='__main__':run_once('experiment',main)
