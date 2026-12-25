"""Clustered by sequence index across all physical tapes and all environments."""
from worlds import *
def rows(name,sub='results'):
    with Path(sub,name+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def index(data,arms,n=48,cases=CASES):
    out={}
    fields=list(data[0])[3:]
    for a in arms:
        for c in cases:
            z=[r for r in data if r['policy']==a and r['case']==c]
            assert [int(r['rep']) for r in z]==list(range(n))
            out[c,a]={k:np.array([float(r[k]) for r in z]) for k in fields}
    assert len(out)*n==len(data)
    return out
def weights(n=48,seed=1022309,draws=20000):
    rng=np.random.default_rng(seed)
    w=np.empty((draws,n),float)
    for i in range(0,draws,250):
        a=rng.integers(0,n,(250,n))
        w[i:i+250]=np.bincount((a+np.arange(250)[:,None]*n).ravel(),minlength=n*250).reshape(250,n)
    return w/n
def ci(x,w):
    lo,hi=np.quantile(w@x,[.025,.975])
    d=int(np.floor(.05*len(x)))
    return dict(diff=x.mean(),lo=lo,hi=hi,trim=np.sort(x)[d:len(x)-d].mean(),
       wins=np.sum(x>1e-12),ties=np.sum(np.abs(x)<=1e-12))
def uniform(cases):return {k:1/len(cases) for k in cases}
PANEL={'main':MAIN,'quick':both('fast'),'durable':both('slow'),'slide':MAIN[::2],
       'press':MAIN[1::2],'static':STATIC,'perm':both('perm'),'swap':SWAP,
       'fastslow':both('fs'),'slowfast':both('sf'),'random':RANDOM,'reverse':REVERSE,
       'noflip':MAIN+STATIC+SWAP+RANDOM}
MIX={k:uniform(v) for k,v in PANEL.items()}
MIX['rare']={**{c:.7/3 for c in STATIC},**{c:.3/4 for c in MAIN}}
MIX.update({c:{c:1.} for c in CASES})
def collect(data,arms,kind,w):
    scores=[]
    pairs=[]
    for name,mix in MIX.items():
        val={}
        for a in arms:
            key=list(data[next(iter(mix)),a])
            if kind=='predict' and not all(c.split('_')[0] in ('fast','slow','fs','sf','rev') for c in mix):
                key=[k for k in key if k not in ['right','joint_right','was_right']]
            if kind=='predict' and a in ['fast','mid','slow']:
                key=[k for k in key if k not in ['right','joint_right','was_right','pslow','startslow','finalslow']]
            v=val[a]={f:sum(data[c,a][f]*b for c,b in mix.items()) for f in key}
            scores.append(dict(group=name,policy=a,**{f:v[f].mean() if f in v else '' for f in list(data[MAIN[0],arms[0]])}))
        comparisons=[('memory',a) for a in arms if a!='memory']
        if kind=='loss':
            comparisons+=[('recent','equal'),('recent','quiet'),('long','quiet'),('retime','quiet'),('equal','quiet')]
        fields=['loss','fee','regret','review','task','anymis','stale','second','last'] if kind=='loss' else ['now','future','initial','last','during','report']
        for best,ref in comparisons:
            for k in fields:
                x=val[ref][k]-val[best][k]
                pairs.append(dict(group=name,policy=best,ref=ref,metric=k,**ci(x,w)))
    return scores,pairs
def simulation(check):
    w=weights()
    series=index(rows('series'),ARMS)
    observations=index(rows('forecasts'),WATCH)
    for c in CASES:
        for a in ARMS:
            v=series[c,a]
            np.testing.assert_allclose(v['loss'],v['fee']+v['regret'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(v['fee'],PRICE*(v['review']+v['task'])/T,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(v['review'],v['slide']+v['press'])
            if c in MAIN+SWAP+REVERSE:assert (v['bad']==1536).all()
        for f in ['press','slide','review']:np.testing.assert_array_equal(series[c,'retime'][f],series[c,'memory'][f])
        for a in WATCH:
            v=observations[c,a]
            long=c.split('_')[0] in ['slow','fs','rev']
            early=c.split('_')[0] in ['slow','sf','rev']
            v['right']=(v['pslow']>.5) if long else (v['pslow']<.5)
            v['joint_right']=v['right']&(v['chance']>.5)
            v['was_right']=(v['startslow']>.5) if early else (v['startslow']<.5)
    summaries,contrasts=collect(series,ARMS,'loss',w)
    preds,tests=collect(observations,WATCH,'predict',w)
    for name,data in [('summary',summaries),('contrasts',contrasts),('predict',preds),('tests',tests)]:
        table(name,data,check)
if __name__=='__main__':run_once('stats',lambda:simulation('--verify' in sys.argv))
