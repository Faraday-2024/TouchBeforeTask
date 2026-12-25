"""Prespecified paired comparisons. Run after experiment7e.py."""
from experiment7e import *
from collections import defaultdict
def read(name):
    with open('results/'+name+'.csv',encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def resamples(n,seed=782519):
    draws=np.random.default_rng(seed).integers(0,n,(20000,n))
    weights=np.zeros((len(draws),n),np.int16)
    np.add.at(weights,(np.arange(len(draws))[:,None],draws),1)
    return weights.astype(float)/n
def ci(x,weights):
    lo,hi=np.quantile(weights@x,[.025,.975])
    return dict(mean=x.mean(),lo=lo,hi=hi)
def groups(rows,key):
    bins=defaultdict(list)
    for r in rows:bins[r['case'],r[key]].append(r)
    data={}
    for pair,group in bins.items():
        assert [int(x['rep']) for x in group]==list(range(len(group)))
        data[pair]={f:np.array([float(r[f]) for r in group]) for f in group[0] if f not in ['case',key]}
    return data
def levels(*x):
    return ['r%d_%s'%(r,k) for r in x for k in 'sp']
def combine(data,scenes,method,field):
    return np.mean([data[c,method][field] for c in scenes],axis=0)
def summarize(prefix=''):
    rows=read(prefix+'series')
    d=groups(rows,'policy')
    cases=list(dict.fromkeys(r['case'] for r in rows))
    pols=list(dict.fromkeys(r['policy'] for r in rows))
    n=len(d[cases[0],pols[0]]['rep'])
    assert n==N and pols==ARMS
    samples=resamples(n)
    if prefix:
        mixes={s:[s+'_'+k for k in 'sp'] for s in ['brief','fade']}
    else:
        mixes=dict(primary=levels(35,65,85),weak=levels(50),full=levels(100),
                   known=['stable','mix']+levels(0),bias=['plus','minus'],
                   low=levels(35),middle=levels(65),high=levels(85))
    allgroups={**mixes,**{c:[c] for c in cases}}
    for c,pol in d:
        x=d[c,pol]
        assert len(x['rep'])==n
        x['fee']=(x['task']+x['review']+x['buy'])*PRICE/T
        np.testing.assert_allclose(x['loss'],x['lost']+x['fee'],rtol=0,atol=1e-12)
        assert np.all(x['use']<=x['trigger'])
        assert np.all(x['first_use']>=x['first'])
        assert np.all(x['late_use']<=x['late_response'])
        assert np.all(x['act_reverse']<=x['task'])
        if pol in ['old','naive','reuse']:assert not np.any(x['buy'])
        if pol=='sparse':assert np.max(x['buy'])<=64
        if pol in ['flat','ridge','grid']:
            np.testing.assert_array_equal(x['first'],d[c,'value']['first'])
    summary=[]
    contrasts=[]
    for group,scenes in allgroups.items():
        def get(p,f='loss'):return combine(d,scenes,p,f)
        for pol in pols:
            s=dict(case=group,policy=pol,pairs=n,conditions=len(scenes))
            for field in ['loss','lost','fee','task','review','buy','trigger','use','false_use','wrong_steps',
                          'response','act_reverse','act_target','reversal_after','use_after','late_response',
                          'late_use','late_weight','changes','different','different_any','event_loss','after_loss']:
                s[field]=get(pol,field).mean()
            for f in ['trigger','use','false_use','different_any']:
                s[f+'_count']=int(np.rint(get(pol,f).sum()*len(scenes)))
            summary.append(s)
        for pol in ['grid','early']:
            for ref in pols:
                if ref==pol:continue
                fields=['loss']
                if ref in ['value','flat','grid']:fields+=['lost','fee','event_loss','after_loss']
                for field in fields:
                    delta=get(ref,field)-get(pol,field)
                    contrasts.append(dict(case=group,policy=pol,ref=ref,metric=field,
                         **ci(delta,samples),wins=(delta>1e-12).sum(),ties=(np.abs(delta)<=1e-12).sum()))
    save(prefix+'summary',summary)
    save(prefix+'compare',contrasts)
    forecasts=groups(read(prefix+'forecasts'),'estimator')
    fit=[]
    fitdelta=[]
    for group,scenes in allgroups.items():
        if not all((c,'grid') in forecasts for c in scenes):continue
        for key in EST:
            mse=combine(forecasts,scenes,key,'mse')
            avg=combine(forecasts,scenes,key,'estimate')
            fit.append(dict(case=group,estimator=key,estimate=avg.mean(),mse=mse.mean(),
                            rmse=np.sqrt(mse.mean())))
            if key!='grid':
                gap=mse-combine(forecasts,scenes,'grid','mse')
                fitdelta.append(dict(case=group,ref=key,**ci(gap,samples)))
    save(prefix+'fit',fit)
    save(prefix+'fitdiff',fitdelta)
    print(stamp(),prefix,len(rows),'cases by policy by replicate. Reconciled total charges and common activation.')
if __name__=='__main__':summarize()
