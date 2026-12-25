"""Independent checks of the time-order contrasts, the yoke and the switch test."""
from collections import defaultdict
from pathlib import Path
import csv, math, statistics
def rows(name):
    with Path('diagnostics',name+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def get(tab,**values):
    return next(r for r in rows(tab) if all(r[k]==v for k,v in values.items()))
def close(x,v):
    assert abs(float(x)-float(v))<1.e-10,(x,v)
def ledger(tab,T):
    d={}
    for r in rows(tab):
        close(.08*(float(r['review'])+float(r['task']))/T,r['fee'])
        close(float(r['fee'])+float(r['regret']),r['loss'])
        key=(r['case'],int(r['rep']),r['policy'])
        assert key not in d
        d[key]=r
    return d
def order():
    values=defaultdict(dict)
    for r in rows('order'):
        close(.08*(float(r['review'])+float(r['task']))/384,r['fee'])
        close(float(r['fee'])+float(r['regret']),r['loss'])
        close((64*float(r['first'])+320*float(r['late']))/384,r['loss'])
        values[int(r['rep'])][r['memory'],r['past'],r['future_kind']]=float(r['loss'])
    assert len(values)==256
    deltas=defaultdict(list)
    for d in values.values():
        assert len(d)==8
        match=lambda m:(d[m,'fast','fast']+d[m,'slow','slow'])/2
        swap=lambda m:(d[m,'slow','fast']+d[m,'fast','slow'])/2
        deltas['keep_match'].append(swap('keep')-match('keep'))
        deltas['reset_match'].append(swap('reset')-match('reset'))
        deltas['keep_on_match'].append(match('reset')-match('keep'))
        deltas['keep_on_switch'].append(swap('reset')-swap('keep'))
        deltas['interaction'].append(deltas['keep_on_match'][-1]-deltas['keep_on_switch'][-1])
    for k,v in deltas.items():
        close(statistics.mean(v),get('order_paired',group='all',future_kind='pooled',metric='loss',comparison=k)['diff'])
    print('Order: all 256 complete matched cubes, costs and 5 contrasts verified.')
def burst():
    d=ledger('burst',3072)
    assert len(d)==5760
    main=['fast_s','fast_p','slow_s','slow_p']
    records=rows('burst_anchor')
    assert len(records)==720
    for r in records:
        a=r['case'],int(r['rep'])
        p,s,w=[d[(*a,k)] for k in ('pair','single','wide')]
        close(s['review'],r['anchor'])
        close(int(p['review'])-int(s['review']),r['second'])
        for f in ['press','slide','review']:close(w[f],p[f])
        assert 0<=int(r['shifted'])<=int(r['second'])<=int(r['anchor'])
        assert 18*int(r['second'])<=int(r['gap'])<=66*int(r['second'])
    for ref in ['single','wide','memory','quiet','iid','mid','backoff']:
        delta=[float(d[c,j,ref]['loss'])-float(d[c,j,'pair']['loss']) for c in main for j in range(48)]
        close(statistics.mean(delta),get('burst_paired',group='main',policy='pair',ref=ref,metric='loss')['diff'])
    for a in ['memory','pair','single','wide','quiet']:
        result=[int((float(r['pslow'])-.5)*(1 if r['case'].startswith('slow') else -1)>0)
            for r in rows('burst_pred') if r['policy']==a and r['case'] in main]
        close(statistics.mean(result),get('burst_summary',group='main',policy=a)['right'])
        print(a,sum(result),'correct directions of',len(result))
    print('Paired checks: 5760 costs, 720 schedules, 7 contrasts verified.')
def challenge():
    d=ledger('doubt',3072)
    assert len(d)==3840
    for env in ['own','extra']:
        for a in ['alarm','memory','clip','recent','equal']:
            for j in range(96):
                for initial in ['f','s']:
                    r0=d[env+'_'+initial+'f',j,a]
                    r1=d[env+'_'+initial+'s',j,a]
                    assert r0['at']==r1['at']
                    assert r0['before']==r1['before']
                    for r in (r0,r1):
                        assert int(r['report'])==max(int(r['before']),int(r['response']))
                        if env=='extra':assert r['review']==d[env+'_ss',j,'alarm']['review']
            if a!='alarm':
                change=[float(d[env+'_'+name,j,a]['after'])-float(d[env+'_'+name,j,'alarm']['after'])
                     for name in ['fs','sf'] for j in range(96)]
                close(statistics.mean(change),get('doubt_paired',group=env+'_swap',metric='after',policy='alarm',ref=a)['diff'])
    print('Autonomous doubt: 3840 ledgers, alarm accounting, 8 contrasts verified.')
def together():
    d=ledger('combine',3072)
    assert len(d)==3840
    for group,types in [('all',['ff','fs','sf','ss']),('swap',['fs','sf']),('same',['ff','ss'])]:
        for ref in ['pair_memory','own_recent','pair_clip','own_memory','pair_alarm']:
            schedule,rule=ref.split('_')
            for metric in ['loss','after','right']:
                results=[]
                for t in types:
                    for j in range(96):
                        def result(mode,a):
                            r=d[mode+'_'+t,j,a]
                            if metric=='right':
                                val=int((float(r['slow'])-.5)*(1 if t[1]=='s' else -1)>0)
                                assert val==int(r[metric])
                                return -val
                            return float(r[metric])
                        results.append(result(schedule,rule)-result('pair','recent'))
                close(statistics.mean(results),get('combine_paired',group=group,policy='pair_recent',ref=ref,metric=metric)['diff'])
    print('Combined: 3840 ledgers and 45 contrasts checked independently.')
if __name__=='__main__':
    order()
    burst()
    challenge()
    together()
