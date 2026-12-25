"""Recompute calibration cutoffs, event scoring and visible-feedback checks."""
from pathlib import Path
import csv
import numpy as np
from study import STAT,CASES,W,save,replay,scene,World,Model6,bank

def read(name):
    with open(Path('results')/(name+'.csv'),encoding='utf8') as f:
        return list(csv.DictReader(f))
def check():
    cal=read('calibration')
    assert len(cal)==192
    th=read('thresholds')[0]
    for stat in STAT:
        t=max(np.quantile([float(r[stat]) for r in cal if r['case']==case],.95,method='higher') for case in ('stable','mix'))
        assert t==float(th[stat])
    summary=read('summary')
    assert len(summary)==21
    for case in CASES:
        trial=read('trial_'+case)
        assert len(trial)==384
        for stat in STAT:
            series=[r for r in trial if r['method']==stat]
            assert [int(r['rep']) for r in series]==list(range(128))
            a=early=hit=0
            for r in series:
                alarm=bool(r['first_step'])
                assert alarm==(float(r['peak'])>float(th[stat]))
                assert int(r['alarm'])==alarm
                a+=int(alarm)
                if alarm: assert W<=int(r['first_step'])<=3072
                if r['onset']:
                    delta=int(r['first_step'] or 9999)-int(r['onset'])
                    assert int(r['early'])==int(delta<0)
                    assert int(r['hit'])==int(0<=delta<384)
                    early+=int(delta<0)
                    hit+=int(0<=delta<384)
            s=next(r for r in summary if r['case']==case and r['method']==stat)
            assert (a,early,hit)==tuple(int(s[k] or 0) for k in ('alarms','early','hits'))
    print('Verified frozen thresholds and 2688 sequence scores.',flush=True)
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    w=World(te,m,scale,8,719130)
    scene(w,m,'mix')
    prev=replay(w,m)
    # Remove all event times / labels and replace true scoring outcomes after making visible tape.
    w.state=w.line=w.aged=w.label=w.y=None
    post=replay(w,m)
    for x,y in zip(prev,post): np.testing.assert_array_equal(x,y)
    print('Labels and scoring outcomes removed. All 24576 choices replayed with identical detector traces and counts.')

if __name__=='__main__':
    check()
