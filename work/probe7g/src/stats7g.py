"""All differences reported as reference minus candidate."""
from trial7g import *
from scoring7e import resamples,ci,groups,read

def weights(mix):
    return {c:w/len(cases) for w,cases in mix for c in cases}
def strata(cases):
    sets={}
    if cases==PRIMARY+SHIFT:
        sets['primary']=weights([(0.25,['stable'])]+[(.25,both(z)) for z in ['temp','perm','twice']])
        for name in ['temp','perm','twice','r100','r60']:
            sets[name]=weights([(1,both(name))])
        sets['restored']=weights([(1,both('temp')+both('twice'))])
    else:
        sets['stress']=weights([(1,cases)])
        for name in ['long','pulse']:sets[name]=weights([(1,both(name))])
    sets.update({c:{c:1.} for c in cases})
    return sets

def analyze(prefix=''):
    rows=read(prefix+'series')
    data=groups(rows,'policy')
    cases=list(dict.fromkeys(r['case'] for r in rows))
    assert len(rows)==len(cases)*N*len(POL)
    metrics=[f for f in rows[0] if f not in ('case','policy','rep','onset')]
    boot=resamples(N,833117)
    ss=[]
    pp=[]
    for (c,p),u in data.items():
        assert len(u['rep'])==N
        np.testing.assert_allclose(PRICE*(u['task']+u['review']+u['buy']+u['add'])/T,u['fee'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(u['regret']+u['fee'],u['loss'],atol=1e-12,rtol=0)
        if p in ['joint','grid','map']:assert np.sum(u['add'])==0
        if p=='once':assert np.max(u['add'])<=1
        if p in TIMERS:
            assert np.all(u['sum_delay']>=4*u['add']) and np.all(u['sum_delay']<=128*u['add'])
        assert (u['mis']<=u['wrong']).all() and (u['wrong']<=u['rev']).all()
        assert np.array_equal(u['ever'],u['longest']>128)
        if p in ['dispute','once']+TIMERS:
            np.testing.assert_array_equal(u['add']>0,data[c,'once']['add']>0)
    for label,mix in strata(cases).items():
        assert abs(sum(mix.values())-1)<1e-12
        use=metrics.copy()
        if 'stable' in mix or any(c.startswith('perm') for c in mix):
            use=[f for f in use if f not in ['post','lag','never','post_daily','post_add']]
        if 'stable' in mix:use.remove('during')
        if not all(c.startswith('perm') for c in mix):use=[f for f in use if not f.startswith('late_')]
        values={}
        for p in POL:
            v=values[p]={f:sum(w*data[c,p][f] for c,w in mix.items()) for f in use}
            avg={f:(v[f].mean() if f in v else '') for f in metrics}
            stats=dict(group=label,policy=p,pairs=N,conditions=len(mix),**avg)
            stats['mean_wait']=avg['sum_delay']/avg['add'] if p in TIMERS and avg['add'] else ''
            ss.append(stats)
        checks=['loss','regret','fee','add','targeted','stale','anymis','post','lag','never','late_add','late_task']
        if prefix:checks+=['restart','plus08','plus40']
        for p in POL:
            if p=='adapt':continue
            for f in checks:
                if f in use:
                    delta=values[p][f]-values['adapt'][f]
                    pp.append(dict(group=label,ref=p,metric=f,**ci(delta,boot),
                      wins=int((delta>1e-12).sum()),ties=int((np.abs(delta)<=1e-12).sum())))
    save(prefix+'summary',ss)
    save(prefix+'paired',pp)
    print(stamp(),len(rows),'rows checked,',len(pp),'contrasts',flush=True)

if __name__=='__main__':analyze()

