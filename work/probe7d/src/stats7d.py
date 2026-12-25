"""Recompute prespecified whole-sequence paired contrasts from trial files."""
from trial import *
def table(name):
    with open('results/'+name+'.csv',newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))
def cutoff():
    cuts=table('thresholds')
    c={float(z['gate']) for z in cuts}
    assert len(c)==1 and c=={max([.5]+[float(x['cut']) for x in cuts])}
    return c.pop()

def process(prefix=''):
    records=table(prefix+'series')
    names=list(dict.fromkeys(r['policy'] for r in records))
    cases=list(dict.fromkeys(r['case'] for r in records))
    assert len(records)==len(cases)*len(names)*128
    groups={}
    summary=[]
    for scene in cases:
        for pol in names:
            sub=[r for r in records if r['case']==scene and r['policy']==pol]
            assert list(map(lambda r:int(r['rep']),sub))==list(range(128))
            x={f:np.array([float(r[f]) for r in sub]) for f in sub[0] if f not in ['case','policy']}
            groups[scene,pol]=x
            x['post_contacts']=x['review']+x['buy']
            x['fee']=PRICE*(x['task']+x['post_contacts'])/T
            x['buy_charged']=x['buy']*PRICE/T
            x['ex_buy_fee']=x['loss']-x['buy_charged']
            x['on_time_steps']=np.where(x['hit'],x['first']-x['onset']+1,np.nan)
            assert np.all((x['hit']==1)==((x['first']>=x['onset'])&(x['first']<x['onset']+384)&
                  (x['chan']==int(scene.endswith('_p')))&scene.startswith(('rev_','half_'))))
            assert np.all(x['onset']==groups[scene,names[0]]['onset'])
            np.testing.assert_allclose(x['loss'],x['regret']+x['fee'],atol=1e-12,rtol=0)
            if pol=='task':assert np.all(x['post_contacts']==0)
            if pol in ['old','naive','task','reuse','opposite']:assert not np.any(x['buy'])
            if pol in ['old','read_only']:assert not np.any(x['any_switch'])
            if pol in ADAPT and not prefix:
                assert np.array_equal(x['peak']>cutoff(),x['any_switch']==1)
            if pol=='sparse':assert np.max(x['buy'])<=64
            if pol=='blind':
                for field in ['task','regret','review','first','peak','mode_steps','pick_changes']:
                    np.testing.assert_array_equal(x[field],groups[scene,'reuse'][field])
                np.testing.assert_allclose(x['ex_buy_fee'],groups[scene,'reuse']['loss'],rtol=0,atol=1e-12)
            s=dict(case=scene,policy=pol,n=len(sub))
            for a in ['hit','any_switch','early','wrong']:
                s[a]=int(x[a].sum())
            s['median_delay']=np.nanmedian(x['on_time_steps']) if s['hit'] else ''
            for a in ['loss','regret','fee','task','post_contacts','review','buy','buy_s',
                      'during_buy','action_changes','pick_changes','useful_steps','wrong_steps',
                      'post_steps','events','event_loss','post_loss','buy_charged','ex_buy_fee','forced']:
                if a in x:s[a]=x[a].mean()
            s['buy_zero']=int((x['buy']==0).sum())
            s['buy_max']=int(x['buy'].max())
            summary.append(s)
    save(prefix+'summary',summary)
    boot=np.random.default_rng(BOOT).integers(0,128,(20000,128))
    paired=[]
    def add(scene,pol,ref,metric,delta):
        lo,hi=np.quantile(delta[boot].mean(1),[.025,.975])
        paired.append(dict(case=scene,policy=pol,ref=ref,metric=metric,mean=delta.mean(),lo=lo,hi=hi,
                           wins=(delta>1e-12).sum(),ties=(abs(delta)<=1e-12).sum()))
    mixtures={'full':['rev_s','rev_p'],'null':NULL}
    if 'half_s' in cases:mixtures['weak']=['half_s','half_p']
    for scene in list(mixtures)+cases:
        items=mixtures.get(scene,[scene])
        def get(pol,field='loss'):
            return np.mean([groups[c,pol][field] for c in items],axis=0)
        for i,pol in enumerate(names):
            for ref in names[:i]:
                add(scene,pol,ref,'saving',get(ref)-get(pol))
        for pol in ['value','reuse']:
            for ref in (['reuse'] if pol=='value' else ['old']):
                for field in ['event_loss','post_loss','fee','regret','ex_buy_fee']:
                    add(scene,pol,ref,field+'_saving',get(ref,field)-get(pol,field))
                add(scene,pol,ref,'hit_increase',get(pol,'hit')-get(ref,'hit'))
        if prefix:
            add(scene,'value','read_only','interaction',
                (get('reuse')-get('value'))-(get('old')-get('read_only')))
            add(scene,'sham','reuse','ex_buy_fee_saving',get('reuse')-get('sham','ex_buy_fee'))
            add(scene,'value','sham','net_real_advantage',get('sham')-get('value'))
            add(scene,'value','blind','net_real_advantage',get('blind')-get('value'))
    save(prefix+'paired',paired)
    print(stamp(),prefix,len(records),'series,',len(paired),'contrasts. Accounting checked.')
if __name__=='__main__':
    process()
    if Path('results/check_series.csv').exists():process('check_')
