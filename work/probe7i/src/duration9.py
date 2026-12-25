"""Post-hoc duration intervention. The 07I replay loop below adds action and evidence tapes."""
from loop9 import *
# Source codes in the added trace: 0 absent, 1 task, 2 legacy audit, 3 additional purchase.
LENGTHS=[8,24,48,95]
SEEDS=[951421,952421,953421,954421]
def store_table(name,rows):
    path=Path('diagnostics')
    path.mkdir(exist_ok=True)
    target=path/(name+'.csv')
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    data=b.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert target.read_bytes()==data
        print(stamp(),'Matched',target,flush=True)
    else:
        with target.open('xb') as f:f.write(data)
def traced(tab,w,h,rec,restore=None,expire=None):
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
    log=np.empty((H,len(r),11),float)
    log[0]=np.column_stack([act,pick,a.audit,a.first,y,fb,fee,cost,paid,seen,supports])
    origin=np.zeros(len(r),int)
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
        origin[verify_now]=np.where(add[verify_now],3,np.where(direct[verify_now],1,2))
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
        log[step]=np.column_stack([act,pick,audit,x,y,fb,fee,cost,paid,seen,supports])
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
        out[p+'_source']=origin[sl]
        out[p+'_prefix_cost']=log[40,selected,7]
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
    out['early_paid']=(out['offer_paid']&(out['offer_at']<=40))
    out['front']=out['wait_prefix_cost']-out['offer_prefix_cost']
    out['tail']=out['gain']-out['front']
    out['equal_fee']=out['gain']+PRICE*out['offer_paid']
    out['wait_daily']=(out['wait_source']==1)
    out['wait_legacy']=(out['wait_source']==2)
    out['wait_missing']=(out['wait_source']==0)
    return out,log


def collect():
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    for i,seed in enumerate(SEEDS):
        w,views=make_world(te,lib,scale,seed,both('perm'),64)
        h,records=explore(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        at,j,k,_,x,*_=records
        onset=np.concatenate([v[3][0] for v in views])
        valid=(at>=onset[j]+64)&(at+H<=T)&(k==j//64)&(x[:,4]>=np.log1p(64)-1e-12)
        ix=np.flatnonzero(valid)
        q=ix[np.unique(j[ix],return_index=True)[1]]
        n=len(q)
        rec=[v[q] for v in records]
        start=np.full(n,DECIDE)
        for d in reversed(LENGTHS):
            stop=start+d
            results,log=traced(tab,w,h[:,0],rec,start,stop)
            if d==95:
                ref=log
                before=results['early_paid']
                ordinary=branches(tab,w,h[:,0],rec,start,stop)
                for f,v in ordinary.items():np.testing.assert_array_equal(results[f],v)
            else:
                np.testing.assert_array_equal(ref[:DECIDE+d],log[:DECIDE+d])
                np.testing.assert_array_equal(results['early_paid'],before)
            for u,obj in enumerate(rec[1]):
                rows.append(dict(length=d,rep=int(i*128+obj),
                  **{f:float(v[u]) if v.dtype.kind=='f' else int(v[u]) for f,v in results.items()}))
        print(stamp(),seed,n,'paired histories with common action and evidence tapes until expiry',flush=True)
    return rows

def stats(rows):
    raw={t:[r for r in rows if r['length']==t] for t in LENGTHS}
    assert len({tuple(r['rep'] for r in v) for v in raw.values()})==1
    assert len({tuple(r['early_paid'] for r in v) for v in raw.values()})==1
    fields='gain gain_keep interaction front tail equal_fee fee_gain regret_gain offer_paid wait_daily wait_legacy wait_missing wait_discard offer_discard wait_discord offer_discord changed_steps'.split()
    for r in rows:
        r['fee_gain']=r['wait_discord_fee']-r['offer_discord_fee']
        r['regret_gain']=r['gain']-r['fee_gain']
    n=len(raw[8])
    rng=np.random.default_rng(957821)
    weights=np.empty((20001,n))
    weights[0]=1.
    for i in range(1,len(weights),250):
        ix=rng.integers(0,n,(250,n))
        weights[i:i+250]=np.bincount((ix+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)
    out=[]
    paired=[]
    early=np.array([r['early_paid'] for r in raw[8]],bool)
    k=np.array([r['channel'] for r in raw[8]],int)
    for label,mask in [('all',np.ones(n,bool)),('paid_by_40',early),('slide',early&(k==0)),('press',early&(k==1))]:
        assert mask.any()
        count=weights@mask
        assert count.min()>0
        values={}
        for length,v in raw.items():
            data=array(v,fields)
            values[length]=(weights@(data*mask[:,None]))/count[:,None]
            s=values[length][0]
            out.append(dict(group=label,length=length,n=int(count[0]),**dict(zip(fields,s))))
        values['95-8']=values[95]-values[8]
        values['95-24']=values[95]-values[24]
        values['95-48']=values[95]-values[48]
        for length,v in values.items():
            for i,f in enumerate(fields[:8]):
                z=v[:,i]
                lo,hi=np.quantile(z[1:],[.025,.975])
                paired.append(dict(group=label,length=length,n=int(count[0]),metric=f,diff=z[0],lo=lo,hi=hi))
    store_table('duration_summary',out)
    store_table('duration_paired',paired)
    print(stamp(),early.sum(),'of',n,'paid within identical first 41 steps.',flush=True)
def main():
    if '--verify' not in sys.argv:assert not Path('diagnostics/duration.csv').exists()
    rows=collect()
    store_table('duration',rows)
    stats(rows)
if __name__=='__main__':execute('duration9',main)
