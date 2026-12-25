"""Cluster-paired scoring of the new episodes, plus pre-specified diagnostic assignment checks."""
from trial8 import *
from scoring7e import resamples,read,groups
BOOT=872813
N=40
SETS={'primary':BASE,'shift':EXTRA,'null':BASE[:5],'restore':both('temp')+both('twice'),
      'temp':both('temp'),'perm':both('perm'),'full':both('r100'),'twice':both('twice'),'weak':both('r60')}
SETS.update({c:[c] for c in BASE+EXTRA})
def bounds(z):
    ok=np.isfinite(z)
    assert ok[0] and ok.sum()>19000
    lo,hi=np.quantile(z[1:][ok[1:]],[.025,.975])
    return dict(diff=z[0],lo=lo,hi=hi)
def summarize_series(weights):
    raw=read('series')
    data=groups(raw,'policy')
    assert len(raw)==N*len(ARMS)*(len(BASE)+len(EXTRA))
    for (c,p),d in data.items():
        order=np.argsort(d['rep'])
        assert np.array_equal(d['rep'][order],np.arange(N))
        for k,v in d.items():d[k]=v[order]
        bill=(d['task']+d['review']+d['buy']+d['add'])*PRICE/T
        np.testing.assert_allclose(d['fee'],bill,rtol=0,atol=1e-12)
        np.testing.assert_allclose(d['loss'],d['regret']+bill,rtol=0,atol=1e-12)
        if p in BLOCK:
            assert (d['plan']<=T//H).all()
            assert (d['add']<=d['delayed']+d['immediate']).all()
            np.testing.assert_array_equal(d['plan']>0,data[c,'random']['plan']>0)
    results=[]
    contrasts=[]
    fields='loss regret fee task review buy add targeted plan immediate delayed incomplete ever stale longest rev wrong mis anymis during post lag never post_daily post_add'.split()
    for label,cases in SETS.items():
        values={}
        enabled=fields.copy()
        if 'stable' in cases:enabled.remove('during')
        if any(c.startswith(('stable','perm')) for c in cases):
            enabled=[f for f in enabled if f not in ['post','lag','never','post_daily','post_add']]
        for p in ARMS:
            d=values[p]={f:np.mean([data[c,p][f] for c in cases],0) for f in enabled}
            results.append(dict(group=label,policy=p,conditions=len(cases),pairs=N,
                      **{f:d[f].mean() if f in d else '' for f in fields}))
        for ref in ARMS:
            if ref=='value':continue
            for f in ['loss','regret','fee','add','plan','anymis','lag','post','stale']:
                if f not in enabled or (f=='plan' and ref not in BLOCK):continue
                x=values[ref][f]-values['value'][f]
                contrasts.append(dict(group=label,ref=ref,metric=f,**bounds(weights@x/N),
                                   wins=(x>1e-12).sum(),ties=(np.abs(x)<=1e-12).sum()))
    save('summary',results)
    save('paired',contrasts)
    print(stamp(),len(raw),'episodes, charges and equal first trigger verified',flush=True)

def rank_values(w,rep,rank,policy,costs,paid):
    # Within one case and target channel, reallocate the plan counts on the paired sample.
    idx=np.argsort(rank,kind='stable')
    rep=rep[idx]
    selected=policy[idx]
    c=costs[idx]
    z=paid[idx]
    def total(x):
        return w@np.bincount(rep,weights=x,minlength=N)
    count=total(np.ones(len(rep)))
    nums=np.stack([total(selected==j) for j in range(3)],axis=1)
    expected=np.divide(nums,np.maximum(1,count)[:,None])
    shuffle=(expected*np.stack([total(x) for x in c.T],axis=1)).sum(1)
    spay=(expected*np.stack([total(x) for x in z.T],axis=1)).sum(1)
    out={'shuffle':(shuffle,spay)}
    for name in ['low_first','high_first']:
        score=np.zeros(len(w))
        spends=np.zeros(len(w))
        for i in range(0,len(w),256):
            sl=slice(i,i+256)
            a=w[sl][:,rep]
            left=a.cumsum(1)-a if name=='low_first' else a[:,::-1].cumsum(1)[:,::-1]-a
            now=np.minimum(a,np.maximum(0,nums[sl,1,None]-left))
            late=np.minimum(a,np.maximum(0,nums[sl,1,None]+nums[sl,2,None]-left))-now
            score[sl]=(a-now-late)@c[:,0]+now@c[:,1]+late@c[:,2]
            spends[sl]=now@z[:,1]+late@z[:,2]
        out[name]=(score,spends)
    return out

def assess(w,rows,models,prior):
    x=array(rows,FULL)
    p=estimate(x,models['value'])
    cnt=estimate(x,models['count'])
    act=decisions(x,models)
    n=len(rows)
    ix=np.arange(n)
    act.update(skip=np.zeros(n,int),now=np.ones(n,int),later=np.full(n,2),fresh=x[:,2].astype(int))
    costs=array(rows,[a+'_cost' for a in CHOICES])
    fees=array(rows,[a+'_fee' for a in CHOICES])
    paid=(array(rows,[a+'_paid_at' for a in CHOICES])>=0).astype(float)
    ret=array(rows,['return64'])[:,0]
    state=np.array([a['case'] for a in rows])
    rep=np.array([int(a['rep']) for a in rows])
    channel=x[:,0].astype(int)
    pred=[]
    for i,r in enumerate(rows):
        pred.append(dict(case=state[i],rep=rep[i],at=r['at'],channel=channel[i],p=p[i,0],
             p_count=cnt[i,0],p_constant=prior,now_est=p[i,1],later_est=p[i,2],
             **{k:y[i] for k,y in act.items() if k in LEARNED}))
    save('predictions',pred)
    ms={'brier':(p[:,0]-ret)**2,'brier_count':(cnt[:,0]-ret)**2,'brier_constant':(prior-ret)**2,
        'return64':ret,'prediction':p[:,0],'now_est':p[:,1],'later_est':p[:,2],
        'now_gain':costs[:,0]-costs[:,1],'later_gain':costs[:,0]-costs[:,2],
        'now_changed':array(rows,['now_changed'])[:,0],'later_changed':array(rows,['later_changed'])[:,0],
        'skip_daily':array(rows,['skip_daily'])[:,0],'now_daily':array(rows,['now_daily'])[:,0],
        'later_daily':array(rows,['later_daily'])[:,0],'now_fee':fees[:,1]-fees[:,0],'later_fee':fees[:,2]-fees[:,0]}
    ranking={}
    for c in BASE+EXTRA:
        for k in [0,1]:
            u=(state==c)&(channel==k)
            if u.any():ranking[c,k]=rank_values(w,rep[u],p[u,0],act['value'][u],costs[u],paid[u])
    summary=[]
    paired=[]
    cal=[]
    subsets={'all':np.ones(n,bool),'low':p[:,0]<.5,'high':p[:,0]>=.5}
    bins=np.digitize(p[:,0],[.2,.5,.8])
    for j in range(4):subsets['bin'+str(j)]=bins==j
    for label,cases in SETS.items():
        u=np.isin(state,cases)
        if not u.any():continue
        def total(x,mask=u):
            return w@np.bincount(rep[mask],weights=x[mask],minlength=N)
        ones=np.ones(n)
        m=total(ones)
        if (m[1:]>0).mean()<.96:continue
        def avg(x):return np.divide(x,m,out=np.full(len(m),np.nan),where=m>0)
        for name,mask in subsets.items():
            take=mask&u
            if not take.any():continue
            cal.append(dict(group=label,subset=name,n=int(take.sum()),clusters=len(set(rep[take])),
                            **{f:y[take].mean() for f,y in ms.items()}))
        for k in ['brier_count','brier_constant']:
            paired.append(dict(group=label,ref=k,metric='Brier',**bounds(avg(total(ms[k]-ms['brier'])))))
        val=act['value']
        anchor=total(costs[ix,val])
        for name,policy in act.items():
            cost=costs[ix,policy]
            summary.append(dict(group=label,policy=name,n=int(m[0]),now=int((policy[u]==1).sum()),
                            later=int((policy[u]==2).sum()),paid=paid[ix,policy][u].sum(),
                            loss=cost[u].mean()/H,gain=(costs[u,0]-cost[u]).mean()))
            if name!='value':
                paired.append(dict(group=label,ref=name,metric='window',**bounds(avg(total(cost)-anchor))))
        for name in ['shuffle','low_first','high_first']:
            z=sum(v[name][0] for (c,k),v in ranking.items() if c in cases)
            payment=sum(v[name][1][0] for (c,k),v in ranking.items() if c in cases)
            summary.append(dict(group=label,policy=name,n=int(m[0]),now=int((val[u]==1).sum()),
                       later=int((val[u]==2).sum()),paid=payment,loss=z[0]/m[0]/H,gain=costs[u,0].mean()-z[0]/m[0]))
            paired.append(dict(group=label,ref=name,metric='window',**bounds(avg(z-anchor))))
        for name in ['low','high']:
            mask=subsets[name]&u
            if not mask.any():continue
            count=total(ones,mask)
            if (count[1:]>0).mean()<.96:continue
            z=total(ms['now_gain'],mask)
            gain=np.divide(z,count,out=np.full(len(z),np.nan),where=count>0)
            paired.append(dict(group=label,ref=name,metric='skip_minus_now',**bounds(gain)))
    save('calibration',cal)
    save('local',summary)
    save('local_paired',paired)
    print(stamp(),len(rows),'decisions scored, reassignment within each condition and channel',flush=True)
def main():
    w=np.vstack([np.ones(N),np.rint(resamples(N,BOOT)*N)])
    tr=read('train')
    models,coef=learn(tr)
    for a,b in zip(coef,read('models'),strict=True):
        assert {k:str(v) for k,v in a.items()}==b
    summarize_series(w)
    assess(w,read('test'),models,array(tr,['return64']).mean())
if __name__=='__main__':execute('stats8',main)

