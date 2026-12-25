"""Exploratory new sample. An isolated reading can be uninformative about duration."""
from evaluate import *
REPS=[1063001,1064001,1065001]
LAGS=np.arange(1,129)
LAG=int(LAGS[np.argmax((1-2*SLOW)**LAGS-(1-2*FAST)**LAGS)])
ACTIVE=['pair','memory','quiet','iid','mid']
SHADOW=['equal','recent','iid']
FOLLOW=['single','wide']
AGENTS=ACTIVE+FOLLOW+['backoff']
def rollout(tab,mem,read,truth_y,agents,plans=None):
    n=mem.shape[1]
    watch=[] if plans is not None else SHADOW
    ids=np.tile(np.arange(n),len(agents))
    u=np.arange(len(ids))
    j=np.arange(n)
    model=Filter(tab,n,agents+watch)
    ix=np.flatnonzero(model.p=='iid')
    if len(ix):model.flat.append((ix,*maps(.5,.5)))
    vis=np.r_[u,np.tile(n+j,len(watch))]
    slot=slots(tab)
    val=voi(tab)
    path=np.empty((T,len(ids),6),np.int8)
    fc=np.empty((T,len(agents)+len(watch),n,5),np.float32)
    first=np.full((T,n),-1,np.int8)
    age=np.zeros((n,2),int)
    since=np.full(n,-300)
    target=np.zeros(n,int)
    original=np.zeros(n,int)
    openq=np.zeros(n,bool)
    for t in range(T):
        x0=mem[t,ids]
        z=model.predict()
        fc[t]=z[:,[4,5,6,7,0]].reshape(-1,n,5)
        a,branch,rev,eligible=task(tab,x0,z[u],slot)
        x=first_read(a,ids,read[t])
        pick=branch[u,x]
        code=x0[u,pick]
        if plans is not None:
            req=plans[t].reshape(-1)
            assert not ((req>=0)&~eligible).any()
        else:
            req=np.full(len(ids),-1,np.int8)
            p=n+j
            req[p]=need(z[p],code[p],val,eligible[p],np.zeros(n,bool))
            who=z[:n,10:12]
            k=who.argmax(1)
            fresh=eligible[:n]&(t-since>=256)&(who[j,k]>.5)&(age[j,k]>=96)&tab.lib.high[k,code[:n]]
            openq[fresh]=True
            since[fresh]=t
            target[fresh]=k[fresh]
            original[fresh]=code[:n][fresh]
            first[t,fresh]=k[fresh]
            later=openq&eligible[:n]&(code[:n]==original)&(t-since>=LAG)&(t-since<=LAG+48)
            sel=fresh|later
            req[j[sel]]=target[sel]
            openq[later|(t-since>LAG+48)]=False
        y=shutter(read[t],ids,pick,req)
        fb=truth_y[t,ids,pick]
        slide,press=direct(a,pick,x,req,y)
        seen=np.column_stack([slide[:n]!=MISS,press[:n]!=MISS])
        age=np.where(seen,0,age+1)
        model.update(code[vis],slide[vis],press[vis],fb[vis])
        path[t]=np.column_stack([a,pick,req,rev,x,y])
    return path.reshape(T,len(agents),n,6),fc,first
def push(tab,mem,first,original):
    m=tab.lib.m
    possible=slots(tab)[mem[...,0],mem[...,1]]
    code=np.where(m.avg[mem[...,0]]<=m.avg[mem[...,1]],mem[...,0],mem[...,1])
    out=first.copy()
    moved=np.zeros(mem.shape[1],int)
    gap=np.zeros_like(moved)
    delays=np.zeros_like(moved)
    for j in range(mem.shape[1]):
        for t in np.flatnonzero(first[:,j]>=0):
            assert original[t,j]==first[t,j]
            z=np.flatnonzero(original[t+1:t+256,j]>=0)
            if not len(z):continue
            assert len(z)==1
            old=t+1+z[0]
            assert t+LAG<=old<=t+LAG+48 and code[t,j]==code[old,j] and original[t,j]==original[old,j]
            select=slice(t+128,t+225)
            later=np.flatnonzero(possible[select,j]&(code[select,j]==code[t,j]))
            new=t+128+later[0] if len(later) else old
            assert out[new,j]==-1
            out[new,j]=first[t,j]
            moved[j]+=new!=old
            gap[j]+=old-t
            delays[j]+=new-t
    assert not ((out>=0)&~possible).any()
    for c in range(4):
        for channel in range(2):
            np.testing.assert_array_equal(((code==c)&(original==channel)).sum(0),((code==c)&(out==channel)).sum(0))
    return out,moved,gap,delays
def forecast2(fc,truth,n,offset,arms):
    out=[]
    for i,a in enumerate(arms):
        x=fc[:,i].astype(float)
        mass=x[...,2]
        slow=np.divide(x[...,3],mass,out=np.full_like(mass,.5),where=mass>0)
        cost=((x[:-32,:,:2]-truth[32:])**2).sum(2)
        d=dict(future=cost[T//2:].mean(0),tail32=cost[-T//4:].mean(0),report=(mass>.9).any(0),
           pslow=slow[-T//4:].mean(0),switch=mass[-T//4:].mean(0))
        for i0,c in enumerate(CASES):
            sl=slice(i0*n,i0*n+n)
            out+=list(record({k:v[sl] for k,v in d.items()},c,a,offset))
    return out
def simulate(tab,raw,scale,seed,offset):
    n=16
    mem,read,y,state=material(raw,tab,scale,n,seed)
    path,fc,first=rollout(tab,mem,read,y,ACTIVE)
    baseline=score(path,tab,mem,read,y,state,n,offset,ACTIVE)
    observations=forecast2(fc,state,n,offset,ACTIVE+['shared_'+x for x in SHADOW])
    out,moved,gap,delay=push(tab,mem,first,path[:,0,:,2])
    seconds=(out>=0).sum(0)-(first>=0).sum(0)
    checks=[]
    for i,c in enumerate(CASES):
        for j in range(n):
            z=i*n+j
            checks.append(dict(case=c,rep=offset+j,anchor=int((first[:,z]>=0).sum()),
                second=int(seconds[z]),shifted=int(moved[z]),gap=int(gap[z]),wide_gap=int(delay[z])))
    print(clock(),seed,'anchor and pairs verified',int(seconds.sum()),'shifted',int(moved.sum()),flush=True)
    del path,fc
    path,fc,_=rollout(tab,mem,read,y,FOLLOW,np.stack([first,out],axis=1))
    baseline+=score(path,tab,mem,read,y,state,n,offset,FOLLOW)
    observations+=forecast2(fc,state,n,offset,FOLLOW)
    del path,fc
    h=old_run(tab,mem,read,y,pols=['backoff'])
    old=h[:,:,:,[0,1,2,7,8,8]].astype(np.int8)
    old[...,5]=np.where(old[...,2]>=0,read[np.arange(T)[:,None,None],np.arange(mem.shape[1]),old[...,1],old[...,2]],MISS)
    baseline+=score(old,tab,mem,read,y,state,n,offset,['backoff'])
    print(clock(),seed,'scored',len(baseline),flush=True)
    return baseline,observations,checks
def stats(b,p,f,check):
    w=weights(48,1067101)
    d=index(b,AGENTS)
    obs=index(p,ACTIVE+['shared_'+a for a in SHADOW]+FOLLOW)
    anchors={(r['case'],int(r['rep'])):r for r in f}
    for c in CASES:
        for a in AGENTS:
            v=d[c,a]
            np.testing.assert_allclose(v['loss'],v['regret']+PRICE*(v['task']+v['review'])/T,rtol=0,atol=1e-12)
        for k in ['review','press','slide']:np.testing.assert_array_equal(d[c,'pair'][k],d[c,'wide'][k])
        for key in ['anchor','second','shifted','gap','wide_gap']:
            d[c,'pair'][key]=np.array([float(anchors[c,i][key]) for i in range(48)])
        np.testing.assert_array_equal(d[c,'single']['review'],d[c,'pair']['anchor'])
        np.testing.assert_array_equal(d[c,'pair']['review'],d[c,'pair']['anchor']+d[c,'pair']['second'])
    for (c,a),r in obs.items():
        if a in ['pair','single','wide','memory','quiet','shared_recent'] and c in MAIN+SWAP+REVERSE:
            slow=c.split('_')[0] in ['slow','fs','rev']
            r['right']=np.where(slow,r['pslow']>.5,r['pslow']<.5).astype(float)
        d.setdefault((c,a),{}).update(r)
    fields=['loss','fee','regret','task','review','anymis','stale','future','tail32','right','report','pslow',
        'switch','anchor','second','shifted','gap','wide_gap']
    pairs=[]
    summaries=[]
    for group,mix in MIX.items():
        scores={}
        for a in AGENTS+['shared_'+s for s in SHADOW]:
            v=scores[a]={k:sum(d[c,a][k]*frac for c,frac in mix.items()) for k in fields if all(k in d[c,a] for c in mix)}
            summaries.append(dict(group=group,policy=a,**{k:v[k].mean() if k in v else '' for k in fields}))
        for a,b0 in [('pair',r) for r in AGENTS if r!='pair']+[('memory',r) for r in ['shared_iid','shared_equal','shared_recent','mid','iid','quiet']]:
            for k in fields[:11]:
                if k not in scores[a] or k not in scores[b0]:continue
                change=(scores[b0][k]-scores[a][k])*(-1 if k=='right' else 1)
                pairs.append(dict(group=group,policy=a,ref=b0,metric=k,**ci(change,w)))
    table('burst_summary',summaries,check,'diagnostics')
    table('burst_paired',pairs,check,'diagnostics')
def main():
    check='--verify' in sys.argv
    print(clock(),'Time to second reading:',LAG,flush=True)
    if not check:assert not Path('diagnostics/burst.csv').exists()
    lib,_,raw,scale=load()
    tab=Tables(lib)
    b=[];p=[];f=[]
    for i,s in enumerate(REPS):
        x,y,z=simulate(tab,raw,scale,s,i*16)
        b+=x;p+=y;f+=z
    table('burst',b,check,'diagnostics')
    table('burst_pred',p,check,'diagnostics')
    table('burst_anchor',f,check,'diagnostics')
    stats(b,p,f,check)
if __name__=='__main__':run_once('burst',main)
