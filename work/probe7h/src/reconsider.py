"""A decision after the second reading and outcome, tested on another paired sample."""
from expiry import *
NEW_SEEDS=[897821,898821,899821,900821]
def evidence(tab,code,ch,y,fb):
    bucket=(fb[:,None]>=tab.lib.m.edges[code]).sum(1)
    like=tab.mix[code,np.where(ch==0,y,MISS),np.where(ch==1,y,MISS),bucket]
    return like[:,0]>like[np.arange(len(ch)),2+5*ch]

def decide_later(tab,w,h,rec,switch):
    at,j,k,_,_,b,h6,d12,code,first=rec
    n=len(j)
    m=4*n
    idx=np.arange(2*m)
    i=idx%n
    env=(idx//n)%4
    onset=np.choose(env,[H,0,33,switch[i]])
    t=at[i]
    js=j[i]
    ch=k[i]
    def reveal(u,side,sig):
        true=w.obs[now[u],js[u],side,sig+1]
        old=w.read[now[u],js[u],side,sig]
        return np.where((step>=onset[u])&(sig==ch[u]),true,old)
    a=Joint(tab,['joint'],2*m,gate(),shadows=False)
    shadow=Joint(tab,['joint'],m,gate(),shadows=False)
    for agent,ix in [(a,i),(shadow,i[:m])]:
        for dst,v in zip(beliefs(agent),[b,h6,d12]):dst[:]=v[ix]
        pr=agent.h[:,1:3]+agent.h[:,4:6]
        agent.previous=np.where(pr.max(1)>.5,pr.argmax(1),-1)
        agent.stage=3
        agent.code=code[ix]
        agent.c=agent.code.copy()
        agent.first=first[ix]
    now=t
    step=0
    pick=h[at,j,1][i]
    act=h[at,j,0][i]
    assert ((act==0)|((act-1)%2!=ch)).all()
    fb=w.feedback[t,js,pick]
    a.audit=ch.copy()
    y=reveal(idx,pick,ch)
    positive=evidence(tab,code[i],ch,y,fb)
    a.observe(y,fb)
    shadow.audit=np.full(m,-1,int)
    shadow.observe(np.full(m,MISS,int),fb[:m])
    cost=w.y[t,js,pick]-w.y[t,js].min(1)+PRICE*((act>0).astype(int)+1)
    when=np.full(2*m,-1,int)
    latest=np.zeros(2*m,bool)
    for step in range(1,H):
        now=t+step
        act=a.request(w.obs[now,js,:,0])
        first0=np.full(len(idx),MISS,int)
        q=act>0
        first0[q]=reveal(q,(act[q]>2).astype(int),(act[q]-1)%2)
        pick=a.select(first0)
        audit,buy=a.review()
        pending=when[:m]<0
        check=(step>=33)&(when<0)&(audit<0)&(a.c<4)&tab.lib.high[ch,a.code]
        audit[check]=ch[check]
        when[check]=step
        y=np.full(len(idx),MISS,int)
        ok=audit>=0
        y[ok]=reveal(ok,pick[ok],audit[ok])
        fb=w.feedback[now,js,pick]
        if check.any():
            latest[check]=evidence(tab,a.code[check],ch[check],y[check],fb[check])
        cost+=w.y[now,js,pick]-w.y[now,js].min(1)+PRICE*((act>0).astype(int)+ok)
        if pending.any():
            for z in (act,first0,pick,audit,buy,y,fb,check,cost):
                np.testing.assert_array_equal(z[:m][pending],z[m:][pending])
            shadow.stage=3
            shadow.code=a.code[:m]
            shadow.c=a.c[:m]
            shadow.first=first0[:m]
            shadow.audit=audit[:m]
            shadow.observe(y[:m],fb[:m])
        a.observe(y,fb)
        if check.any():
            u=np.flatnonzero(check[:m])
            for original,alt in zip(beliefs(a),beliefs(shadow)):
                np.testing.assert_allclose(original[m+u],original[u],atol=1e-13,rtol=0)
                original[m+u]=alt[u]
    np.testing.assert_array_equal(when[:m],when[m:])
    np.testing.assert_array_equal(latest[:m],latest[m:])
    rows=[]
    for r in range(m):
        rows.append(dict(world=WORLDS[env[r]],id=int(js[r]),channel=int(ch[r]),at=int(t[r]),
            switch=int(onset[r]),first=int(positive[r]),second=int(latest[r]),time=int(when[r]),
            keep=cost[r],erase=cost[m+r]))
    return rows

def analyze_new(rows):
    result=[]
    effects=[]
    sets={k:[r for r in rows if r['world']==k] for k in WORLDS}
    assert len({tuple(r['rep'] for r in s) for s in sets.values()})==1
    n=len(sets['P'])
    rng=np.random.default_rng(902099)
    weights=np.empty((20001,n))
    weights[0]=1/n
    for i in range(1,len(weights),250):
        x=rng.integers(0,n,(250,n))
        weights[i:i+250]=np.bincount((x+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)/n
    for group,keys in [('all',WORLDS)]+[(k,[k]) for k in WORLDS]:
        def mat(f):return np.array([[r[f] for r in sets[k]] for k in keys])
        channel=mat('channel')
        ok=mat('time')>=0
        first=mat('first')>0
        second=mat('second')>0
        keep=mat('keep')
        change=mat('erase')-keep
        rule=ok&~first&second
        stats={}
        avg=lambda v:weights@v.mean(0)
        for name,mask in [('discord',rule),('keep',ok&False),('erase',ok),('second',ok&second),('first',ok&~first)]:
            stats[name]=avg(keep+change*mask)
            result.append(dict(group=group,policy=name,paths=ok.size,second=ok.sum(),
                               removed=mask.sum(),loss=stats[name][0]))
        shuffle=avg(keep)
        for k in range(2):
            mask=(channel==k)&ok
            fraction=avg(rule&mask)/np.maximum(avg(mask),1e-12)
            shuffle+=fraction*avg(change*mask)
        stats['shuffle']=shuffle
        result.append(dict(group=group,policy='shuffle',paths=ok.size,second=ok.sum(),removed=rule.sum(),loss=shuffle[0]))
        for name,score in stats.items():
            if name=='discord':continue
            z=score-stats['discord']
            lo,hi=np.quantile(z[1:],[.025,.975])
            effects.append(dict(group=group,ref=name,diff=z[0],lo=lo,hi=hi))
    write('reconsider_summary',result)
    write('reconsider_paired',effects)
def main():
    if '--verify' not in sys.argv:assert not (OUT/'reconsider.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    for batch,seed in enumerate(NEW_SEEDS):
        w,views=make_world(te,lib,scale,seed,both('perm'),64)
        h,records=roll(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        at,j,k,_,x,*_=records
        onset=np.concatenate([v[3][0] for v in views])
        ix=np.flatnonzero((at>=onset[j]+64)&(at+H<=T)&(k==j//64)&(x[:,4]>=np.log1p(64)-1e-12))
        q=ix[np.unique(j[ix],return_index=True)[1]]
        switch=np.random.default_rng(seed+917).integers(1,65,128)[j[q]]
        part=decide_later(tab,w,h[:,0],[z[q] for z in records],switch)
        for r in part:r['rep']=batch*128+r['id']
        rows.extend(part)
        print(stamp(),seed,len(q),'of 128 histories, equal actions, costs and evidence before decision',flush=True)
    write('reconsider',rows)
    analyze_new(rows)
    print(stamp(),'Reconsideration check finished',flush=True)
if __name__=='__main__':execute('reconsider',main)

