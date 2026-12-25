"""Predictions are scored on identical evidence. Decisions also face their own closed loop."""
from test11 import *
PANEL11={'main':MAIN,'same':['ff','ss'],'swap':['fs','sf'],'static':['stable','perm'],
    'noflip':[k for k in CONDITIONS if k!='rev'],**{s:[s] for s in CONDITIONS}}
def groups11():
    for k,c in PANEL11.items():yield k,uniform(c)
    yield 'rare',{**{c:.3/4 for c in MAIN},'stable':.35,'perm':.35}
def data11(name,agents):
    return index(rows(name),agents,N,CONDITIONS)
def checks(d):
    for c in CONDITIONS:
        for a in LABELS:
            v=d[c,a]
            np.testing.assert_allclose(v['loss'],v['fee']+v['regret'],rtol=0,atol=1.e-11)
            np.testing.assert_allclose(v['fee'],PRICE*(v['task']+v['review'])/T,rtol=0,atol=1.e-11)
            np.testing.assert_array_equal(v['review'],v['slide']+v['press'])
            if a!='backoff':assert ((v['zero']>=0)&(v['zero']<=v['task']+v['review'])).all()
            if a not in ['cheap','backoff','wide']:
                np.testing.assert_array_equal(v['review'],v['anchors']+v['second'])
                assert (v['paid_natural']<=v['natural']).all()
                if a in EXPERTS:np.testing.assert_array_equal(v['second'],v['offers'])
                if a=='single':assert (v['second']==0).all()
                if a=='organic':np.testing.assert_array_equal(v['offers'],v['second']+v['natural'])
        for f in ['anchors','second','slide','press','review']:np.testing.assert_array_equal(d[c,'wide'][f],d[c,'gate'][f])
def summarize(d,w,kind,check):
    if kind=='action':
        fields='loss fee regret after task review anchors offers second moved natural paid_natural slide press right report anymis stale weight slow zero'.split()
        metrics='loss fee regret review after right anymis report stale'.split()
        comparisons=[('gate',b) for b in LABELS if b not in ['gate','random']]
        comparisons+=[('score',b) for b in ['keep','fade','blend','single','organic']]+[('fade','keep')]
        agents=LABELS
    else:
        fields='logloss late_log brier late tail start_weight end_weight strong anystrong min_weight max_weight'.split()
        metrics=fields[:5]
        comparisons=[('score',b) for b in EXPERTS[1:]]+[('fade','keep')]
        agents=EXPERTS
    summaries=[];paired=[]
    for g,mix in groups11():
        for sub,ix in [('',np.arange(N)),('_slide',np.arange(0,N,2)),('_press',np.arange(1,N,2))]:
            if sub and g not in ['main','same','swap','static','perm','rev']:continue
            boot=weights(len(ix),1133701) if sub else w
            vals={}
            for a in agents:
                v=vals[a]={f:sum(d[c,a][f][ix]*z for c,z in mix.items()) for f in fields if
                     all((d[c,a][f][ix]>=0).all() for c in mix) and not(kind=='forecast' and a!='score' and f not in metrics)}
                summaries.append(dict(group=g+sub,policy=a,n=len(ix)*len(mix),**{f:v[f].mean() if f in v else '' for f in fields}))
            for a,b in comparisons:
                for f in metrics:
                    if not (f in vals[a] and f in vals[b]):continue
                    z=(vals[b][f]-vals[a][f])*(-1 if f=='right' else 1)
                    paired.append(dict(group=g+sub,policy=a,ref=b,metric=f,**ci(z,boot)))
    table(kind,summaries,check)
    table(kind+'_paired',paired,check)
def windows(w,check):
    raw=rows('test')
    cases=np.array([r['case'] for r in raw])
    rep=np.array([int(r['rep']) for r in raw])
    x=np.array([[float(r[k]) for k in RICH] for r in raw])
    fields='skip buy skip_fee buy_fee gain picks actions'.split()
    a={f:np.array([float(r[f]) for r in raw]) for f in fields}
    np.testing.assert_allclose(a['skip']-a['buy'],a['gain'],atol=1.e-12)
    co=coefficients()
    predictions={k:predict(x,v) for k,v in co.items()}
    decisions={k:v>0 for k,v in predictions.items()}
    decisions['organic']=x[:,3]==0
    for k,f in decisions.items():
        a[k]=np.where(f,a['buy'],a['skip'])
        a[k+'_rate']=f.astype(float)
    a['natural']=x[:,3]
    a['change']=(a['picks']>0).astype(float)
    a['fee_gain']=a['skip_fee']-a['buy_fee']
    a['regret_gain']=a['gain']-a['fee_gain']
    for k,p in predictions.items():
        a[k+'_mse']=(p-a['gain'])**2
    a['mean_est']=predictions['gate']
    a['selected_gain']=a['skip']-a['gate']
    a['natural_gain']=a['gain']*a['natural']
    summaries=[];paired=[];detail=[]
    for i,r in enumerate(raw):
        detail.append(dict(case=r['case'],rep=rep[i],step=r['step'],**{k:v[i] for k,v in predictions.items()}))
    def total(z,q):return w@np.bincount(rep[q],weights=z[q],minlength=N)
    for label,cs in PANEL11.items():
        q=np.isin(cases,cs)
        n=total(np.ones(len(x)),q)
        if n[0]==0:continue
        if n.min()==0:continue
        dist={k:total(f,q)/n for k,f in a.items()}
        shuffled=np.zeros(len(n))
        for c in cs:
            for ch in [0,1]:
                for code in [0,1]:
                    sel=(cases==c)&(x[:,0]==ch)&(x[:,1]==code)
                    if sel.any():
                        rate=total(a['gate_rate'],sel)/np.maximum(total(np.ones(len(x)),sel),1.)
                        shuffled+=rate*total(a['gain'],sel)
        dist['shuffle']=dist['skip']-shuffled/n
        summaries.append(dict(group=label,n=int(n[0]),**{k:v[0] for k,v in dist.items()}))
        for name in ['gain','regret_gain','fee_gain','shuffle','organic','short','buy','skip','mse']:
            if name=='mse':delta=dist['short_mse']-dist['gate_mse']
            elif name.endswith('gain'):delta=dist[name]
            else:delta=dist[name]-dist['gate']
            lo,hi=np.quantile(delta[1:],[.025,.975])
            paired.append(dict(group=label,metric=name,diff=delta[0],lo=lo,hi=hi))
    table('predictions',detail,check)
    table('local',summaries,check)
    table('local_paired',paired,check)
def main():
    check='--verify' in sys.argv
    w=np.vstack([np.ones((1,N)),N*weights(N,1133701)])
    d=data11('series',LABELS)
    checks(d)
    summarize(d,w[1:]/N,'action',check)
    summarize(data11('forecasts',EXPERTS),w[1:]/N,'forecast',check)
    windows(w,check)
if __name__=='__main__':run_once('stats',main)
