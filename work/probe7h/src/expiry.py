"""Remove one paid contact from the posterior, preserving the history the agent generated."""
from twins import *
WORLDS=['P','R','L','J']
POLICY=['keep','mask','erase']
BATCHES=[891313,892313,893313,894313]

def beliefs(a):return a.b,a.h,a.dist
def compare_states(a,b):
    for x,y in zip(a,b):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-13)

def intervene(tab,w,h,rec,switch):
    at,j,k,_,_,b,h6,d12,code,first=rec
    n=len(j)
    size=n*len(WORLDS)
    ids=np.arange(3*size)
    item=ids%n
    which=ids//size
    env=ids//n%4
    t=at[item]
    js=j[item]
    ch=k[item]
    start=np.choose(env,[H,0,33,switch[item]])
    keep=slice(0,size)
    mask=slice(size,2*size)
    erase=slice(2*size,3*size)
    a=Joint(tab,['joint'],len(ids),gate(),shadows=False)
    for buf,z in zip(beliefs(a),[b,h6,d12]):buf[:]=z[item]
    pr=a.h[:,1:3]+a.h[:,4:6]
    a.previous=np.where(pr.max(1)>.5,pr.argmax(1),-1)
    pick=h[at,j,1][item]
    act=h[at,j,0][item]
    assert np.all((act==0)|((act-1)%2!=ch))
    a.stage=3
    a.code=code[item]
    a.c=a.code.copy()
    a.first=first[item]
    a.audit=np.where(which==1,-1,ch)
    def reveal(index,side,signal):
        actual=w.obs[now[index],js[index],side,signal+1]
        old=w.read[now[index],js[index],side,signal]
        return np.where((signal==ch[index])&(step>=start[index]),actual,old)
    now=t
    step=0
    z=a.audit>=0
    extra=np.full(len(ids),MISS,int)
    extra[z]=reveal(z,pick[z],ch[z])
    a.observe(extra,w.feedback[t,js,pick])
    # First shadow gets the original evidence. Second shadow has only the actual outcome on step zero.
    shadow=Joint(tab,['joint'],2*size,gate(),shadows=False)
    for dst,src in zip(beliefs(shadow),beliefs(a)):
        dst[:size]=src[erase]
        dst[size:]=src[mask]
    fee=PRICE*((act>0).astype(int)+1)
    raw=w.y[t,js,pick]-w.y[t,js].min(1)
    before=(fee+raw).copy()
    after=np.zeros_like(before)
    spent=np.zeros(len(ids),int)
    hit=np.full(len(ids),-1,int)
    same=np.ones(size,bool)
    mismatch_after=np.zeros(size,int)
    for step in range(1,H):
        if step==33:
            for posterior,hedge in zip(beliefs(a),beliefs(shadow)):
                compare_states([posterior[erase]],[posterior[keep]])
                compare_states([posterior[erase]],[hedge[:size]])
                compare_states([posterior[mask][same]],[hedge[size:][same]])
                posterior[erase]=hedge[size:]
        now=t+step
        act=a.request(w.obs[now,js,:,0])
        first0=np.full(len(ids),MISS,int)
        q=act>0
        first0[q]=reveal(q,(act[q]>2).astype(int),(act[q]-1)%2)
        pick=a.select(first0)
        audit,buy=a.review()
        purchase=(step>=33)&(spent==0)&(audit<0)&(a.c<4)&tab.lib.high[ch,a.code]
        spent+=purchase
        hit[purchase]=step
        audit[purchase]=ch[purchase]
        y=np.full(len(ids),MISS,int)
        measured=audit>=0
        y[measured]=reveal(measured,pick[measured],audit[measured])
        fb=w.feedback[now,js,pick]
        bill=PRICE*((act>0).astype(int)+measured)
        diff=w.y[now,js,pick]-w.y[now,js].min(1)
        raw+=diff
        fee+=bill
        if step<33:before+=bill+diff
        else:after+=bill+diff
        actions=np.column_stack([act,pick,first0,audit,y,buy,purchase,fb])
        if step<33:
            np.testing.assert_array_equal(actions[erase],actions[keep])
            same&=(actions[erase]==actions[mask]).all(1)
            def actual(v):return np.tile(v[erase],2)
            shadow.stage=3
            shadow.audit=actual(audit)
            shadow.code=actual(a.code)
            shadow.c=actual(a.c)
            shadow.first=actual(first0)
            shadow.observe(actual(y),actual(fb))
        else:
            np.testing.assert_array_equal(actions[erase][same],actions[mask][same])
            mismatch_after+=(actions[erase]!=actions[keep]).any(1)
        a.observe(y,fb)
    np.testing.assert_allclose(raw+fee,before+after,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(before[keep],before[erase])
    np.testing.assert_array_equal(after[erase][same],after[mask][same])
    assert np.all((spent==0)|(spent==1))
    rows=[]
    for i in range(size):
        j0=i%n
        row=dict(world=WORLDS[i//n],id=int(j[j0]),channel=int(k[j0]),at=int(at[j0]),
                 switch=int(start[i]),same=int(same[i]),changed_after=int(mismatch_after[i]))
        for r,name in enumerate(POLICY):
            for f,v in [('before',before),('after',after),('fee',fee),('raw',raw),
                        ('time',hit),('paid',spent),('total',before+after)]:
                row[name+'_'+f]=v[r*size+i].item()
        rows.append(row)
    return rows

def stats(rows):
    results=[]
    paired=[]
    for subset in ['all','slide','press']:
        group={key:[r for r in rows if r['world']==key and (subset=='all' or r['channel']==int(subset=='press'))] for key in WORLDS}
        n=len(group['P'])
        assert len({tuple(r['rep'] for r in v) for v in group.values()})==1
        rng=np.random.default_rng(896533)
        weights=np.empty((20001,n))
        weights[0]=1/n
        for i in range(1,len(weights),250):
            ix=rng.integers(0,n,(250,n))
            weights[i:i+250]=np.bincount((ix+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)/n
        for key,v in group.items():
            fields=[k for k in v[0] if k not in ['world','channel','id','at','rep','switch']]
            z={f:np.array([r[f] for r in v],float) for f in fields}
            same=z['same'].astype(bool)
            avg=dict(group=subset,world=key,n=n,**{f:x.mean() for f,x in z.items()})
            avg['any_change']=(z['changed_after']>0).mean()
            avg['partial']=int(sum((z[p+'_paid']==0).sum() for p in POLICY))
            results.append(avg)
            for p,q in [('keep','mask'),('keep','erase'),('erase','mask')]:
                for stat in ['before','after','total','raw','fee']:
                    gap=z[p+'_'+stat]-z[q+'_'+stat]
                    sample=weights@gap
                    lo,hi=np.quantile(sample[1:],[.025,.975])
                    paired.append(dict(group=subset,world=key,metric=stat,p=p,q=q,n=n,
                       diff=sample[0],lo=lo,hi=hi,identical=int(same.sum()),same_diff=gap[same].mean() if same.any() else ''))
        del weights
    write('expiry_summary',results)
    write('expiry_paired',paired)

def main():
    if '--verify' not in sys.argv:assert not (OUT/'expiry.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    for i,seed in enumerate(BATCHES):
        w,views=make_world(te,lib,scale,seed,both('perm'),64)
        h,records=roll(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        at,j,k,_,x,*_=records
        onset=np.concatenate([v[3][0] for v in views])
        ix=np.flatnonzero((at>=onset[j]+64)&(at+H<=T)&(k==j//64)&(x[:,4]>=np.log1p(64)-1e-12))
        q=ix[np.unique(j[ix],return_index=True)[1]]
        switch=np.random.default_rng(seed+917).integers(1,65,128)[j[q]]
        part=intervene(tab,w,h[:,0],[v[q] for v in records],switch)
        for r in part:r['rep']=i*128+r['id']
        rows.extend(part)
        print(stamp(),seed,len(q),'of 128 histories. Equal prefix and shadow state checks passed.',flush=True)
    write('expiry',rows)
    stats(rows)
    print(stamp(),'Memory intervention complete.',flush=True)
if __name__=='__main__':execute('expiry',main)

