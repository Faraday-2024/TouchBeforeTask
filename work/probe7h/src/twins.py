"""Matched histories with controlled interventions on a single sensor's recovery time."""
from trial8 import *
from scoring7e import resamples,read
import io
OUT=Path('diagnostics')
KEYS=['P','R','L']
OPTIONS=['none','early','late','both']
SEEDS=[884503,885503,886503,887503]

def write(name,rows):
    OUT.mkdir(exist_ok=True)
    f=OUT/(name+'.csv')
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    data=buf.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert data==f.read_bytes(),name
        print(stamp(),'Matched',name,flush=True)
    else:
        with f.open('xb') as g:g.write(data)

def run_twins(tab,w,h,rec,model):
    at,j,k,choice,x,b,h6,d12,code,first=rec
    n=len(j)
    control=replay(tab,w,h,rec)
    def repeat(z):return np.concatenate([z]*12)
    idx=np.arange(12*n)
    js=repeat(j)
    ch=repeat(k)
    t=repeat(at)
    env=idx//(4*n)
    option=(idx//n)%4
    early=(option%2)==1
    delayed=option>=2
    a=Joint(tab,['joint']*12,n,gate(),shadows=False)
    a.b[:]=repeat(b)
    a.h[:]=repeat(h6)
    a.dist[:]=repeat(d12)
    pr=a.h[:,1:3]+a.h[:,4:6]
    a.previous=np.where(pr.max(1)>.5,pr.argmax(1),-1)
    a.stage=3
    a.code=repeat(code)
    a.c=a.code.copy()
    a.first=repeat(first)
    act=repeat(h[at,j,0])
    assert ((act==0)|((act-1)%2!=ch)).all()
    pick=repeat(h[at,j,1])
    now=repeat(at)
    a.audit=np.where(early,ch,-1)
    def reveal(u,side,signal,step):
        # Only elements that have been purchased; distinguish restored and still independent.
        original=w.read[now[u],js[u],side,signal]
        native=w.obs[now[u],js[u],side,1+signal]
        ok=((env[u]==1)|((env[u]==2)&(step>=33)))&(ch[u]==signal)
        return np.where(ok,native,original)
    y=np.full(12*n,MISS,int)
    y[early]=reveal(early,pick[early],ch[early],0)
    feedback=w.feedback[now,js,pick]
    # Decision to commission another check depends only on the actual extra contact and its outcome.
    u=np.flatnonzero(early)
    bin0=(feedback[u,None]>=tab.lib.m.edges[a.code[u]]).sum(1)
    s=np.where(ch[u]==0,y[u],MISS)
    p=np.where(ch[u]==1,y[u],MISS)
    lik=tab.mix[a.code[u],s,p,bin0]
    positive=np.zeros(len(idx),bool)
    positive[u]=lik[:,0]>lik[np.arange(len(u)),2+5*ch[u]]
    a.observe(y,feedback)
    bill=PRICE*((act>0).astype(int)+early)
    cost=w.y[now,js,pick]-w.y[now,js].min(1)+bill
    fee=bill.copy()
    daily=np.zeros(len(idx),int)
    altered=np.zeros(len(idx),int)
    paid=np.zeros(len(idx),int)
    applied=np.full(len(idx),-1,int)
    reverted=np.zeros(len(idx),int)
    for step in range(1,H):
        now=t+step
        act=a.request(w.obs[now,js,:,0])
        first0=np.full(len(idx),MISS,int)
        task=act>0
        first0[task]=reveal(task,(act[task]>2).astype(int),(act[task]-1)%2,step)
        pick=a.select(first0)
        audit,buy=a.review()
        place=delayed&(paid==0)&(step>D)&(audit<0)&(a.c<4)&tab.lib.high[ch,a.code]
        audit[place]=ch[place]
        applied[place]=step
        paid+=place
        y=np.full(len(idx),MISS,int)
        ok=audit>=0
        y[ok]=reveal(ok,pick[ok],audit[ok],step)
        if step<=64:daily+=(a.c>=4)&((act-1)%2==ch)
        altered+=pick!=pick[env*4*n+idx%n]
        reverted+=a.reverse
        bill=PRICE*(task.astype(int)+ok)
        cost+=w.y[now,js,pick]-w.y[now,js].min(1)+bill
        fee+=bill
        if step<=D:
            for z in [act,pick,audit,y,first0,cost]:np.testing.assert_array_equal(z[:4*n],z[8*n:])
        a.observe(y,w.feedback[now,js,pick])
    for i,key in enumerate(CHOICES):
        sl=slice(n*i,(i+1)*n)
        np.testing.assert_allclose(cost[sl],control[key+'_cost'],atol=1e-11,rtol=0)
        np.testing.assert_array_equal(daily[sl],control[key+'_daily'])
        np.testing.assert_array_equal(altered[sl],control[key+'_changed'])
    # Before the latent restoration at step 33, P and L have identical evidence.
    np.testing.assert_array_equal(positive[:4*n],positive[8*n:])
    pred=estimate(x,model['value'])
    plan=decisions(x,model)['value']
    rows=[]
    for i,key in enumerate(KEYS):
        start=4*n*i
        plus=positive[start+n:start+2*n]
        np.testing.assert_array_equal(plus,positive[start+3*n:start+4*n])
        for a0 in range(n):
            row=dict(world=key,id=int(j[a0]),channel=int(k[a0]),at=int(at[a0]),
                     predicted_return=pred[a0,0],value_plan=plan[a0],supports_recovery=int(plus[a0]))
            for r,name in enumerate(OPTIONS):
                ix=start+r*n+a0
                for f,z in [('cost',cost),('fee',fee),('daily',daily),('altered',altered),
                            ('reverse',reverted),('paid',paid),('time',applied)]:
                    row[name+'_'+f]=z[ix].item()
            rows.append(row)
    return rows

def collect():
    lib,_,te,scale=load()
    tab=Tables(lib)
    models={name:array([r for r in read('models') if r['policy']==name],NAMES) for name in LEARNED[1:]}
    rows=[]
    for i,seed in enumerate(SEEDS):
        w,views=make_world(te,lib,scale,seed,both('perm'),64)
        h,records=roll(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        at,j,k,_,x,*_=records
        onset=np.concatenate([v[3][0] for v in views])
        # Only the evaluator constructs the scenario. No onset or true channel is passed into the learner.
        mask=(at>=onset[j]+64)&(at+H<=T)&(k==j//64)&(x[:,4]>=np.log1p(64)-1e-12)
        ix=np.flatnonzero(mask)
        q=ix[np.unique(j[ix],return_index=True)[1]]
        assert len(q)>0
        part=run_twins(tab,w,h[:,0],[z[q] for z in records],models)
        for r in part:
            r['rep']=i*128+r['id']
            r['onset']=int(onset[r['id']])
        rows.extend(part)
        print(stamp(),seed,len(q),'of 128 same-history decisions. P replay, pre-33 parity and paid actions verified.',flush=True)
    return rows

def summarize(rows):
    result=[]
    cond=[]
    policies=[]
    for subset in ['all','slide','press']:
        by={w:[r for r in rows if r['world']==w and (subset=='all' or r['channel']==int(subset=='press'))] for w in KEYS}
        ids=[r['rep'] for r in by['P']]
        n=len(ids)
        assert len(set(ids))==n
        for f in ['rep','predicted_return','value_plan','at','channel']:
            assert len({tuple(r[f] for r in v) for v in by.values()})==1
        rng=np.random.default_rng(889391)
        weights=np.empty((20001,n))
        weights[0]=1/n
        for offset in range(1,len(weights),250):
            indices=rng.integers(0,n,(250,n))
            weights[offset:offset+250]=np.bincount((indices+np.arange(250)[:,None]*n).ravel(),
                                                  minlength=250*n).reshape(250,n)/n
        def report(tag,values):
            lo,hi=np.quantile(values[1:],[.025,.975])
            cond.append(dict(group=subset,n=n,metric=tag,mean=values[0],lo=lo,hi=hi))
        def col(w,f):return np.array([r[f] for r in by[w]],float)
        gain={}
        means={}
        for w in KEYS:
            fields=dict(group=subset,world=w,eligible=n,all_traces=512 if subset=='all' else 256,
               predicts=col(w,'predicted_return').mean(),pos=col(w,'supports_recovery').mean())
            for name in OPTIONS:
                for f in ['cost','fee','daily','paid','altered','reverse']:
                    fields[name+'_'+f]=col(w,name+'_'+f).mean()
                fields[name+'_any_daily']=(col(w,name+'_daily')>0).mean()
            result.append(fields)
            m=means[w]=weights@array(by[w],[z+'_cost' for z in OPTIONS])
            for index,name in enumerate(OPTIONS[1:]):
                delta=m[:,0]-m[:,index+1]
                gain[w,name]=delta
                report(w+'_none_minus_'+name,delta)
            report(w+'_early_minus_both',m[:,1]-m[:,3])
            report(w+'_late_minus_early',m[:,2]-m[:,1])
            report(w+'_daily_return',weights@(col(w,'none_daily')>0))
        report('R_minus_P_early_gain',gain['R','early']-gain['P','early'])
        report('L_minus_P_late_gain',gain['L','late']-gain['P','late'])
        report('R_minus_P_return',weights@((col('R','none_daily')>0).astype(float)-(col('P','none_daily')>0)))
        fields={key:np.stack([col(w,key) for w in KEYS[:2]],axis=1)
              for key in ['supports_recovery','early_cost','both_cost','both_paid']}
        flag=fields['supports_recovery']
        first=fields['early_cost']
        second=fields['both_cost']
        bill=fields['both_paid']
        report('accuracy',weights@((1-flag[:,0]+flag[:,1])/2))
        report('specificity',weights@(1-flag[:,0]))
        report('sensitivity',weights@flag[:,1])
        avg=(means['P']+means['R'])/2
        report('best_pooled_minus_separate',avg.min(1)-(means['P'].min(1)+means['R'].min(1))/2)
        ch=col('P','channel')
        for name,indicator in [('confirm',flag),('doubt',1-flag)]:
            score=weights@((first+indicator*(second-first)).mean(1))
            freq=weights@(indicator*bill).mean(1)
            shuffle=np.zeros(len(weights))
            expense=shuffle.copy()
            for k in np.unique(ch):
                in_group=ch==k
                den=weights@in_group
                pct=(weights@(indicator.mean(1)*in_group))/np.maximum(den,1e-12)
                shuffle+=weights@(first.mean(1)*in_group)+pct*(weights@((second-first).mean(1)*in_group))
                expense+=pct*(weights@(bill.mean(1)*in_group))
            policies.append(dict(group=subset,n=n,policy=name,mean=score[0],second_count=freq[0]*n*2,
                         shuffled=shuffle[0],second_shuffled=expense[0]*n*2,
                         none=avg[0,0],early=avg[0,1],late=avg[0,2],both=avg[0,3]))
            report('shuffle_minus_'+name,shuffle-score)
            for i,key in enumerate(OPTIONS):report(key+'_minus_'+name,avg[:,i]-score)
        del weights
    write('twins_summary',result)
    write('twins_paired',cond)
    write('twins_decision',policies)
def main():
    if '--verify' not in sys.argv:assert not (OUT/'twins.csv').exists()
    rows=collect()
    write('twins',rows)
    summarize(rows)
    print(stamp(),'Twins complete.',flush=True)
if __name__=='__main__':execute('twins',main)

