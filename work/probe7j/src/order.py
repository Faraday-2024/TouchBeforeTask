"""A preplanned time-order intervention with a fixed multiset and a shared recent suffix."""
from evaluate import *
PRE=2304
START=PRE+64
SPAN=384
N=256
SEED=1046009
def reset_rate(x):
    y=x.copy()
    w=x[:,5:].reshape(-1,2,2,4)
    mass=w.sum(2,keepdims=True)
    assert mass.min()>0
    z=w/mass*mass.mean(1,keepdims=True)
    y[:,5:]=z.reshape(-1,16)
    np.testing.assert_allclose(w.sum((1,2)),z.sum((1,2)),atol=1e-14)
    np.testing.assert_allclose(w/mass,z/z.sum(2,keepdims=True),atol=1e-13)
    return y
def episodes_order(tab,raw,scale):
    m=tab.lib.m
    rng=np.random.default_rng(SEED+42)
    w=World(raw,m,scale,N,SEED)
    k=np.arange(N)%2
    j=np.arange(N)
    code=w.obs[...,0]
    donor=w.bad.transpose(1,0,2,3)[j,:,:,k].transpose(1,0,2)
    damaged=np.empty_like(donor)
    for channel in range(2):
        p=m.pk[channel]
        c=p.cumsum(1)
        u=np.clip(1-c[code,donor]+p[code,donor]*rng.random(donor.shape),0,1)
        for v in range(4):
            loc=(k[None,:,None]==channel)&(code==v)
            damaged[loc]=np.minimum(7,np.searchsorted(c[v],u[loc],side='right'))
    line=np.arange(START)[:,None]
    broken=(line<PRE//2)|((line>=PRE)&(line<START-16))
    pick=(m.avg[code[:START,:,1]]<m.avg[code[:START,:,0]]).astype(int)
    codes=code[line,j,pick]
    fb=w.y[line,j,pick]
    channel=rng.integers(0,2,size=(START,N))
    audit=np.where(rng.random((START,N))<1/3,channel,-1)
    reading=np.where(broken&(channel==k),damaged[line,j,pick],w.obs[line,j,pick,1+channel])
    s=np.where(audit==0,reading,MISS)
    p=np.where(audit==1,reading,MISS)
    # Both permutations only relabel already-observed records. Preserve within-state order.
    perms=[]
    for period in [12,192]:
        schedule=balanced(rng,N,PRE,period)
        place=np.where(schedule,np.cumsum(schedule,axis=0)-1,PRE//2+np.cumsum(~schedule,axis=0)-1)
        np.testing.assert_array_equal(np.sort(place,axis=0),np.broadcast_to(np.arange(PRE)[:,None],place.shape))
        np.testing.assert_array_equal(broken[place,0],schedule)
        perms.append(np.vstack([place,np.broadcast_to(line[PRE:],(64,N))]))
    ids=np.tile(j,2)
    perm=np.column_stack(perms)
    hist=Filter(tab,len(ids),['memory'])
    assert np.array_equal(perm[PRE:,:N],perm[PRE:,N:])
    for t in range(START):
        ix=perm[t]
        hist.update(codes[ix,ids],s[ix,ids],p[ix,ids],fb[ix,ids])
    print(clock(),'Verified two orders of 2304 records and identical recent 64 records for',N,'histories.',flush=True)
    plan=hist.dist.reshape(2,N,21)
    reset=reset_rate(hist.dist).reshape(2,N,21)
    restored=np.stack([plan,reset])
    arrays=np.repeat(restored[:,:,None,:,:],2,axis=2)
    shape=(2,2,2,N)
    assert arrays.shape==shape+(21,)
    u=np.tile(j,8)
    r=np.arange(len(u))
    h=Filter(tab,len(u),['memory'])
    h.dist=arrays.reshape(-1,21)
    future=[]
    # Start healthy in both continuations. Common independent uniforms thereafter.
    random=rng.random((SPAN-1,N))
    for length in [12,192]:
        flips=np.cumsum(random<1/length,axis=0)%2
        future.append(np.vstack([np.zeros(N,bool),flips.astype(bool)]))
    future=np.stack(future,axis=1)
    outer=np.tile(np.repeat(np.arange(2),N),4)
    truth=future[:,outer,u]
    true32=truth[32,:,None]&(k[u,None]==np.array([0,1]))
    available=slots(tab)
    values=voi(tab)
    forecasts=h.predict()
    early=((forecasts[:,4:6]-true32)**2).sum(1)
    u0=np.arange(len(u))
    predicted=forecasts[u0,4+k[u]]
    switch=forecasts[:,6]
    pslow=np.divide(forecasts[:,7],switch,out=np.full_like(switch,.5),where=switch>0)
    costs=np.zeros((SPAN,len(u)))
    bills=costs.copy()
    probes=costs.copy()
    review=costs.copy()
    mis=costs.copy()
    for i in range(SPAN):
        t=START+i
        alt=w.obs[t,u, :,1:].copy()
        alt[r,:,k[u]]=np.where(truth[i,:,None],damaged[t,u],alt[r,:,k[u]])
        mem=code[t,u]
        pred=h.predict()
        act,lookup,back,eligible0=task(tab,mem,pred,available)
        x=first_read(act,r,alt)
        pick=lookup[r,x]
        c=mem[r,pick]
        req=need(pred,c,values,eligible0,np.zeros(len(r),bool))
        read=shutter(alt,r,pick,req)
        s0,p0=direct(act,pick,x,req,read)
        h.update(c,s0,p0,w.y[t,u,pick])
        probes[i]=act>0
        review[i]=req>=0
        bills[i]=PRICE*(probes[i]+review[i])
        costs[i]=w.y[t,u,pick]-w.y[t,u].min(1)+bills[i]
        other=normal_choice(m,mem[None],act[None],x[None])[0]
        mis[i]=back&(pick!=other)
    fields=dict(loss=costs.mean(0),fee=bills.mean(0),regret=(costs-bills).mean(0),
        first=costs[:64].mean(0),late=costs[64:].mean(0),review=review.sum(0),task=probes.sum(0),
        anymis=mis.any(0),future=early,forecast=predicted,pslow=pslow,switch=switch,
        bad=truth.sum(0))
    out=[]
    for i,(a,b,c,v) in enumerate(np.ndindex(*shape)):
        out.append(dict(memory=['keep','reset'][a],past=['fast','slow'][b],
            future_kind=['fast','slow'][c],rep=v,channel=int(k[v]),
            **{f:float(z[i]) for f,z in fields.items()}))
    return out
def summarize(records,check):
    keys=list(records[0])[5:]
    v=np.array([[float(r[k]) for k in keys] for r in records]).reshape(2,2,2,N,-1)
    assert len(records)==N*8
    loc={k:i for i,k in enumerate(keys)}
    np.testing.assert_allclose(v[...,loc['loss']],v[...,loc['fee']]+v[...,loc['regret']],rtol=0,atol=1e-12)
    np.testing.assert_allclose(v[...,loc['fee']],PRICE*(v[...,loc['task']]+v[...,loc['review']])/SPAN,rtol=0,atol=1e-12)
    for name in ['forecast','pslow','switch']:
        np.testing.assert_array_equal(v[:,:,0,:,loc[name]],v[:,:,1,:,loc[name]])
    np.testing.assert_allclose(v[1,:,:,:,loc['pslow']],.5,rtol=0,atol=1e-12)
    scores=[]
    pairs=[]
    for label,s in [('all',np.arange(N)),('slide',np.arange(0,N,2)),('press',np.arange(1,N,2))]:
        w=weights(len(s),1047307)
        for a,b,c in np.ndindex(2,2,2):
            val=v[a,b,c,s].mean(0)
            scores.append(dict(group=label,memory=['keep','reset'][a],past=['fast','slow'][b],
               future_kind=['fast','slow'][c],n=len(s),**dict(zip(keys,val))))
        for group,sub in [('pooled',[0,1]),('fast',[0]),('slow',[1])]:
            good=np.mean([v[:,i,i] for i in sub],axis=0)
            bad=np.mean([v[:,1-i,i] for i in sub],axis=0)
            crossed=bad-good
            contrasts={'keep_match':crossed[0],'reset_match':crossed[1],'interaction':crossed[0]-crossed[1],
                'keep_on_match':good[1]-good[0],'keep_on_switch':bad[1]-bad[0]}
            for key,vals in contrasts.items():
                for field in ['loss','regret','fee','first','late','future','task','review','anymis']:
                    pairs.append(dict(group=label,future_kind=group,comparison=key,metric=field,
                        **ci(vals[s,loc[field]],w)))
    table('order_summary',scores,check,'diagnostics')
    table('order_paired',pairs,check,'diagnostics')
def main():
    check='--verify' in sys.argv
    if not check:assert not Path('diagnostics/order.csv').exists()
    lib,_,raw,scale=load()
    print(clock(),'Orders',flush=True)
    records=episodes_order(Tables(lib),raw,scale)
    table('order',records,check,'diagnostics')
    summarize(records,check)
if __name__=='__main__':run_once('order',main)
