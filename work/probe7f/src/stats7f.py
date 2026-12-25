"""Whole-sequence paired summaries, never pool correlated rows as independent replications."""
from trial7f import *
from scoring7e import read,groups,resamples,ci,combine

GROUPS=dict(primary=levels(40,60,80),known=['stable','mix']+levels(0),bias=['plus','minus'],
    independent=levels(0),low=levels(40),mid=levels(60),high=levels(80),full=levels(100),
    brief=EXTRA[:2],fade=EXTRA[2:])
GROUPS.update({c:[c] for c in CASES+EXTRA})

def summarize():
    main=groups(read('series'),'policy')
    replay=groups(read('shadow'),'policy')
    assert len(main)==len(ARMS)*len(CASES+EXTRA)
    boot=resamples(N,811941)
    for (case,name),x in main.items():
        assert len(x['rep'])==N
        assert np.all(x['any_reverse']==(x['first']<T))
        assert np.all(x['reverse']==x['correct']+x['wrong'])
        assert np.all(x['altered']<=x['reverse'])
        assert np.all(x['reverse']<=x['task'])
        if name in ['old','quiet']:assert not x['buy'].any()
        if name=='old':assert not x['reverse'].any()
        if name=='sparse':assert np.max(x['buy'])<=64
        np.testing.assert_allclose(x['fee'],PRICE*(x['task']+x['review']+x['buy'])/T,atol=1e-12,rtol=0)
        np.testing.assert_allclose(x['loss'],x['regret']+x['fee'],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(x['onset'],main[case,'grid']['onset'])
    for (case,name),x in replay.items():
        np.testing.assert_allclose(x['before_gain']+x['after_gain'],x['saving'],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(x['before'],main[case,'grid']['before_steps'])
    result=[]
    diffs=[]
    single=[]
    single_diffs=[]
    for group,scenes in GROUPS.items():
        def get(p,f='loss'):return combine(main,scenes,p,f)
        def once(p,f='saving'):return combine(replay,scenes,p,f)
        for name in ARMS:
            s=dict(case=group,policy=name,pairs=N,conditions=len(scenes))
            for field in ['loss','regret','fee','stage_loss','post_loss','task','review','buy','reverse',
                          'altered','correct','wrong','wrong_altered','post_reverse','post_altered',
                          'before_steps','before_reverse','changes','pick_diff']:
                s[field]=get(name,field).mean()
            for field in ['pre','any_reverse','altered_any','any_wrong','wrong_choice','correct_any','different']:
                s[field]=int(np.rint(get(name,field).sum()*len(scenes)))
            result.append(s)
            if name!='joint':
                for field in ['loss','fee','regret','stage_loss','post_loss','buy','reverse','post_reverse']:
                    delta=get(name,field)-get('joint',field)
                    diffs.append(dict(case=group,ref=name,metric=field,**ci(delta,boot),
                        favorable=(delta>1e-12).sum(),tied=(np.abs(delta)<=1e-12).sum()))
        for name in COUNTER:
            s=dict(case=group,policy=name)
            for field in ['saving','before_gain','after_gain','before_fee','before','changed','early_changed',
                          'stage_gain','post_gain','pick_diff']:
                s[field]=once(name,field).mean()
            single.append(s)
            for field in ['saving','before_gain','after_gain']:
                delta=once('joint',field)-(0 if name=='joint' else once(name,field))
                single_diffs.append(dict(case=group,ref='grid' if name=='joint' else name,
                                     metric=field,**ci(delta,boot)))
    for nm,x in [('summary',result),('paired',diffs),('shadow_summary',single),('shadow_paired',single_diffs)]:
        save(nm,x)
    print(stamp(),'Reconciled all bills, response counts and one-step differences.',flush=True)
if __name__=='__main__':summarize()
