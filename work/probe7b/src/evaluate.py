"""Checks, paired uncertainty and aggregate results for stage 07B."""
from test_channels import *
import csv

def read_csv(name):
    with open('results/'+name+'.csv',encoding='utf8') as f:
        return list(csv.DictReader(f))

def arr(v,k):
    return np.array([float(r[k]) if r[k]!='' else np.nan for r in v])

def interval(d,boot):
    lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    return dict(diff=d.mean(),low=lo,high=hi)

def summarize():
    cal=read_csv('cal')
    thresholds=read_csv('thresholds')
    assert len(cal)==4*14*96 and len(thresholds)==14
    boot=np.random.default_rng(725808).integers(0,128,size=(20000,128))
    summary=[]
    pairs=[]
    for name in TEST:
        data=read_csv('scores_'+name)
        assert len(data)==128*14
        allsets={}
        for h in thresholds:
            p,k=h['plan'],h['method']
            g=[v for v in data if v['plan']==p and v['method']==k]
            c=[v for v in cal if v['plan']==p and v['method']==k]
            th=max(np.quantile([float(t['peak']) for t in c if t['case']==a],.95,method='higher') for a in NULL)
            assert len(c)==4*96 and th==float(h['cut'])
            d={key:arr(g,key) for key in g[0] if key not in ('plan','case','method')}
            assert np.array_equal(d['rep'],np.arange(128)) and np.all(d['threshold']==th)
            np.testing.assert_array_equal(d['peak']>th,d['alarm'])
            np.testing.assert_allclose(d['loss'],d['regret']+PRICE*(d['task']+d['audit']+d['extra'])/T,rtol=0,atol=1e-14)
            hit=(d['start']>=0)&(d['first']>=d['start'])&(d['first']<d['start']+384)
            loc=not np.isnan(d['correct']).all()
            np.testing.assert_array_equal(hit,d['hit'])
            if loc:np.testing.assert_array_equal(d['correct'],hit&(d['target']==d['guess']))
            assert np.all(d['extra']<=T//16)
            delay=(d['first']-d['start']+1)[hit]
            summary.append(dict(case=name,plan=p,method=k,alarm=int(d['alarm'].sum()),early=int(d['early'].sum()),
                hit=int(hit.sum()),correct=int(d['correct'].sum()) if loc else '',
                hit_delay=float(np.median(delay)) if hit.any() else '',
                extra=d['extra'].mean(),loss=d['loss'].mean(),
                orig_focus=d['base_focus'].mean(),extra_focus=d['extra_focus'].mean()))
            allsets[p,k]=d
        for z in ['extra','loss','task','audit','regret','start']:
            np.testing.assert_array_equal(allsets['coin','group'][z],allsets['suspect','group'][z])
        for a,b in [('coin','base'),('suspect','coin')]:
            q,r=allsets[a,'group'],allsets[b,'group']
            np.testing.assert_allclose(q['loss']-r['loss'],(q['extra']-r['extra'])*PRICE/T,atol=1e-14)
        if name not in ('rev_s','rev_p'):continue
        for a,k,b,l,key in [('base','group','base','bias','hit'),
             ('suspect','group','suspect','bias','hit'),('suspect','group','base','group','correct'),
             ('coin','group','base','group','correct'),('suspect','group','coin','group','correct'),
             ('base','group','base','sign','correct'),('suspect','group','suspect','sign','correct'),
             ('suspect','only_new','coin','only_new','correct')]:
            x=allsets[a,k][key]
            y=allsets[b,l][key]
            pairs.append(dict(case=name,left=a+'_'+k,right=b+'_'+l,metric=key,
                           wins=int((x>y).sum()),losses=int((x<y).sum()),**interval(x-y,boot)))
    save('summary',summary)
    save('paired',pairs)
    print('All calibration cutoffs, cost accounting, event scoring and exposure matches passed.')

def independent():
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    w=World(te,m,scale,8,728311)
    setup(w,m,'rev_p')
    payload=[w.obs[...,0],w.read,w.feedback,w.which]
    tape,obs,b=collect(m,*payload)
    unselected=1-tape[...,3]
    t=np.arange(T)[:,None]
    j=np.arange(w.n)[None,:]
    w.feedback[t,j,unselected]=np.nan
    w.state=w.line=w.y=w.aged=w.label=None
    t2,o2,b2=collect(m,*payload)
    for a,c in zip([tape,obs,b],[t2,o2,b2]):np.testing.assert_array_equal(a,c)
    # Additional readings were isolated; 07A diagnostics exactly reappear on the base tape.
    from study import replay
    old=replay(w,m)[0]
    for i,(k,z,_) in enumerate(metrics(m,tape,obs,b,'base')):
        if i<2:np.testing.assert_allclose(z,old[...,i],rtol=0,atol=1e-12)
    print('Masked feedback, true scores and event metadata. 24576 choices unchanged. 07A baseline detectors agree.')
if __name__=='__main__':
    summarize()
    independent()
