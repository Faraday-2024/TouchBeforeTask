"""All environment labels and alternative candidate outcomes stay outside the policy."""
from strategy import *
def build(tab,raw,scale,n,seed,cases=CONDITIONS):
    assert n%2==0
    mem,r,y,hidden=material(raw,tab,scale,n,seed,STATIC+REVERSE)
    rng=np.random.default_rng(seed+789)
    j=np.arange(n)
    k=j%2
    normal=r[:,:n]
    corrupt=r[:,j+n*(1+k)]
    backward=r[:,j+n*(3+k)].copy()
    # material() only reverses during its own designated slow periods. For 'rev' use that tape as is.
    revstate=hidden[:,j+n*(3+k)]
    cut=rng.integers(1024,1793,n)
    t=np.arange(T)[:,None]
    u=rng.random((T,n))
    init=rng.integers(0,2,n)
    streams=[];states=[];ends=[]
    for name in cases:
        if name=='rev':
            streams.append(backward);states.append(revstate)
            ends.append(cut)
            continue
        if name=='stable':bad=np.zeros((T,n),bool)
        elif name=='perm':bad=np.ones((T,n),bool)
        elif name=='coin':bad=u<.5
        else:
            if name=='multi':
                slow=((t//768+j)%2)>0
            else:slow=np.where(t<cut,name[0]=='s',name[1]=='s')
            transition=u<np.where(slow,1/192,1/12)
            transition[0]=init
            bad=np.cumsum(transition,axis=0)%2!=0
        states.append(bad[...,None]&(k[None,:,None]==np.arange(2)))
        streams.append(np.where(bad[...,None,None],corrupt,normal))
        ends.append(cut)
    ix=np.tile(j,len(cases))
    return mem[:,ix],np.concatenate(streams,1),y[:,ix],np.concatenate(states,1),np.concatenate(ends)
def run(tab,mem,read,y,seed,policies,coef=None,planned=None):
    T0,n=mem.shape[:2]
    z=Twin(tab,n,policies)
    schedule=Schedule(z,coef)
    ids=np.tile(np.arange(n),len(policies))
    r=z.ix
    capture='random' in policies
    collect='score' in policies
    if capture:
        start=policies.index('random')*n
        samples=[]
        rng=np.random.default_rng(seed+501)
        coin=rng.random((T0,n))<.5
    if collect:
        assert policies[0]=='score'
        fields=np.zeros((T0,n,9),np.float32)
        log=np.zeros((T0,n,4),np.float32)
    path=np.empty((T0,z.n,6),np.int8)
    parent=np.full((T0,n),-1,np.int8)
    stats=np.zeros((z.n,9),float)
    assert len(RICH)==30
    for t in range(T0):
        act,pick,c,x,rev,eligible=choose(z,mem[t,ids],read[t],ids)
        if collect:
            for h,q in enumerate([z.a,z.b]):
                fields[t,:,h*2:h*2+2]=q[:n,4:6]
            fields[t,:,4]=z.w[:n]
            fields[t,:,5:7]=z.q[:n,4:6]
            fields[t,:,7]=z.q[:n,6]
            fields[t,:,8]=ratio(z.q[:n,6],z.q[:n,7])
        if t>=T0-512:
            stats[:,0]+=z.w/512
            stats[:,1]+=ratio(z.q[:,6],z.q[:,7])/512
        stats[:,2]=np.maximum(stats[:,2],z.q[:,6])
        if planned is not None:
            req=planned[t]
            assert not ((req>=0)&~eligible).any()
        else:
            req,anchor,due=schedule.assign(z,t,c,eligible,coin[t,ids] if capture else False)
            stats[:,3]+=anchor
            stats[:,4]+=due
            stats[:,5]+=due&(req!=-1)
            stats[:,6]+=due&(schedule.seen>0)
            stats[:,7]+=due&(req!=-1)&(schedule.seen>0)
            if 'gate' in policies:
                off=policies.index('gate')*n
                sub=slice(off,off+n)
                parent[t]=np.where(anchor[sub],req[sub],-1)
            if capture and t+H<=T0 and len(schedule.due):
                good=(schedule.due>=start)&(schedule.due<start+n)
                d=schedule.due[good]
                if len(d):
                    samples.append((np.full(len(d),t),ids[d],schedule.target[d],schedule.x[good],z.score[d],
                       z.engine.dist[d],z.engine.dist[z.n+d],(req[d]>=0)))
        extra=shutter(read[t],ids,pick,req)
        fb=y[t,ids,pick]
        s,p=direct(act,pick,x,req,extra)
        if planned is None:schedule.observe(z,c,s,p,fb)
        pr0,pr1=z.advance(c,s,p,fb)
        stats[:,8]+=z.zero
        if collect:
            p0=pr0[:n];p1=pr1[:n]
            log[t]=-np.log(np.stack([(1-z.w[:n])*p0+z.w[:n]*p1,p0,p1,.5*(p0+p1)],axis=1))
        path[t]=np.column_stack([act,pick,req,rev,x,extra])
    np.testing.assert_allclose(z.engine.dist.sum(1),1,atol=1e-10,rtol=0)
    rec=[np.concatenate(a) for a in zip(*samples)] if capture and samples else None
    return path.reshape(T0,len(policies),n,6),stats.reshape(len(policies),n,9),parent,rec,(fields,log) if collect else None
def fork(tab,mem,read,y,actual,rec,cases,n,offset):
    at,j,k,x,level,prior0,prior1,taken=rec
    d=len(j)
    assert (at+H<=T).all()
    z=Twin(tab,d,['skip','buy'])
    z.score=np.tile(level,2)
    z.engine.dist=np.concatenate([prior0,prior0,prior1,prior1])
    ids=np.tile(j,2)
    r=z.ix
    cost=np.zeros(2*d)
    fee=cost.copy()
    changes=np.zeros(d,int)
    prices=changes.copy()
    at2=np.tile(at,2)
    replay=np.arange(d)+taken*d
    for step in range(H):
        t=at2+step
        act,pick,code,signal,rev,possible=choose(z,mem[t,ids],read[t,ids],r)
        req=np.full(len(r),-1,int)
        if step==0:
            assert possible.all()
            req[d:]=k
        extra=shutter(read[t,ids],r,pick,req)
        fb=y[t,ids,pick]
        s,p=direct(act,pick,signal,req,extra)
        z.advance(code,s,p,fb)
        trace=np.column_stack([act,pick,req,rev,signal,extra])
        if not np.array_equal(trace[replay],actual[at+step,j]):raise AssertionError(('replay',step))
        bill=PRICE*((act>0).astype(int)+(req>=0))
        fee+=bill
        cost+=bill+fb-y[t,ids].min(1)
        changes+=pick[d:]!=pick[:d]
        prices+=act[d:]!=act[:d]
    gain=cost[:d]-cost[d:]
    return [dict(case=cases[j[u]//n],rep=offset+int(j[u]%n),step=int(at[u]),bought=int(taken[u]),
      **{key:float(v) for key,v in zip(RICH,x[u],strict=True)},skip=cost[u],buy=cost[u+d],
      gain=gain[u],skip_fee=fee[u],buy_fee=fee[u+d],picks=int(changes[u]),actions=int(prices[u]))
      for u in range(d)]
def train(verify):
    if not verify:assert not Path('results/train.csv').exists()
    lib,va,_,scale=load()
    tab=Tables(lib)
    print(clock(),'Training on calibration tapes only',flush=True)
    mem,read,y,_,_=build(tab,va,scale,N,TRAINSEED,TRAIN)
    hist,_,_,rec,_=run(tab,mem,read,y,TRAINSEED,['random'])
    print(clock(),'Training forks',len(rec[0]),flush=True)
    raw=fork(tab,mem,read,y,hist[:,0],rec,TRAIN,N,0)
    co=fit_models(raw)
    table('train',raw,verify)
    table('models',[dict(policy=p,key=k,beta=v) for p in co for k,v in zip(['bias']+RICH,co[p])],verify)
def fit_models(data):
    x=np.array([[float(r[k]) for k in RICH] for r in data])
    y=np.array([float(r['gain']) for r in data])
    return {'gate':fit(x,y,len(RICH)),'short':fit(x,y,len(BASE))}
def coefficients():
    co=fit_models(rows('train'))
    check=rows('models')
    for p in co:np.testing.assert_array_equal(co[p],[float(r['beta']) for r in check if r['policy']==p])
    return co
if __name__=='__main__':run_once('train',lambda:train('--verify' in sys.argv))
