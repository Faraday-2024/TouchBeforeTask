"""Check case-level costs, counterfactual timing, exported controller and paired uncertainty."""
import csv
import hashlib
from pathlib import Path
import argparse
import numpy as np
from controller import Recheck

def read(name):
    with Path('results',name+'.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def near(x,y):
    if abs(float(x)-float(y))>1.e-9:
        raise ValueError((x,y))
def aggregate(table,summary):
    a=read(table)
    b=read(summary)
    assert {(z['scene'],z['method']) for z in a}=={(z['scene'],z['method']) for z in b}
    for summaryrow in b:
        sub=[z for z in a if z['scene']==summaryrow['scene'] and z['method']==summaryrow['method']]
        assert len(sub)==64 and {int(z['rep']) for z in sub}==set(range(64))
        for key in list(summaryrow)[2:]:
            x=[float(z[key]) for z in sub if z[key]!='']
            if x:
                near(summaryrow[key],np.mean(x))
            else:
                assert summaryrow[key]==''
    return a
def main(hashes):
    if hashes:
        for line in Path('SHA256SUMS').read_text(encoding='utf8').splitlines():
            expected,key=line.split('  ',1)
            assert hashlib.sha256(Path(key).read_bytes()).hexdigest()==expected,key
    scores=aggregate('scores','summary')
    assert len(scores)==4224
    for z in scores:
        near(float(z['total']),float(z['regret'])+.08*(float(z['task'])+float(z['audits'])))
        near(float(z['task']),float(z['slide'])+float(z['press']))
        near(int(z['audit_count']),3072*float(z['audits']))
    quota={(z['scene'],z['rep']):int(z['audit_count']) for z in scores if z['method']=='adaptive'}
    for z in scores:
        if z['method'] in ('equal_random','equal_period'):
            assert int(z['audit_count'])==quota[z['scene'],z['rep']]
    for z in read('differences'):
        sub=[a for a in scores if a['scene']==z['scene']]
        def aligned(method):
            return np.array([float(a['total']) for a in sorted(sub,key=lambda b:int(b['rep'])) if a['method']==method])
        diff=aligned(z['comparator'])-aligned('adaptive')
        near(z['reduction'],diff.mean())
        near(z['percent'],100*diff.mean()/aligned(z['comparator']).mean())
        near(z['wins'],(diff>1.e-12).sum())
    for source in ['extra','simple','timing']:
        result=aggregate(source,source+'_summary')
    counts={(z['scene'],z['rep']):z['audit_count'] for z in result if z['method']=='adaptive'}
    assert all(z['audit_count']==counts[z['scene'],z['rep']] for z in result if z['method']=='rotated')
    times=read('audit_times')
    for z in result:
        if z['scene']=='recover':
            assert int(z['audit_count'])==len([r for r in times if r['method']==z['method'] and r['rep']==z['rep']])
    ctrl=Recheck()
    replay=read('replay_check')
    assert sum(int(a['episodes']) for a in replay)==98304
    assert max(float(a['difference']) for a in replay)<1.e-9
    # First input is an ordinary free reading, never an extra audit.
    for row in read('history_tests'):
        flags=[]
        for key in ['low','high']:
            ctrl.restart()
            for _ in range(int(row['length'])):
                assert ctrl.start(int(row['left']),int(row['right']))==row['action']
                assert ctrl.choose(int(row['read']))==(int(row['selected']),False)
                ctrl.update(float(row[key+'_cost']))
            near(ctrl.good,row['b_'+key])
            assert ctrl.start(int(row['next_left']),int(row['next_right']))=='none'
            side,flag=ctrl.choose()
            assert side==int(row['next_selected'])
            near(ctrl.net,row['net_'+key])
            flags.append(flag)
        assert flags[0]!=flags[1]
    assert min(int(z['length']) for z in read('history_tests'))==5
    print('All checks passed. Main streams',len(scores),'additional timing streams',len(result),
          'feedback contrasts',len(read('history_tests')),'replay decisions',sum(int(a['episodes']) for a in replay))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--hashes',action='store_true')
    main(ap.parse_args().hashes)
