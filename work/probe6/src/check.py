"""Offline integrity checks and grouped uncertainty on reversals. Read-only."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from active import bank,PRICE
from analyze import col,read,subset
from belief import Model6
from reproduce import FILES

def main():
    if '--hashes' in sys.argv:
        for line in Path('SHA256SUMS').read_text().splitlines():
            h,name=line.split('  ',1)
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
        print('Archive SHA256 check passed')
    for name in FILES:
        assert Path(name).is_file()
    assert len(read('episodes'))==6*7*64
    assert len(read('intervention'))==128*(6*7+9)
    assert int(read('replay')[0]['steps'])==64*3072
    assert len(read('gate'))==128*7*7
    for name in ['fixed','gated_fixed']:
        cal=subset(read('gate_cal'),method=name)
        options=sorted(set(col(cal,'period')))
        selected=min(options,key=lambda p:col(cal,'loss')[col(cal,'period')==p].mean())
        assert np.all(col(subset(read('gate'),method=name),'period')==selected)
    for table in ['episodes','challenge','intervention','gate']:
        rows=read(table)
        np.testing.assert_allclose(col(rows,'loss'),col(rows,'regret')+
                PRICE*(col(rows,'task')+col(rows,'audits'))/3072,rtol=0,atol=1e-12)
    rows=subset(read('intervention'),scene='mix')
    groups={m:subset(rows,method=m) for m in set(r['method'] for r in rows)}
    for name in ['periodic_best','shift_best','same_random']:
        np.testing.assert_array_equal(col(groups['four'],'audits'),col(groups[name],'audits'))
    np.testing.assert_array_equal(col(groups['delete_matched'],'audits'),col(groups['delete_recovery'],'audits'))
    np.testing.assert_array_equal(col(groups['delete_matched'],'audits'),col(groups['four'],'audits')-col(groups['four'],'after'))
    boot=np.random.default_rng(1237).integers(0,128,size=(20000,128))
    for name in ['four','passive','same_random']:
        d=subset(read('strict'),method=name)
        key=[(r['rep'],r['start'],r['sensor']) for r in d]
        rep=col(d,'rep').astype(int)
        n=np.bincount(rep,minlength=128)
        np.testing.assert_array_equal(n,col(groups[name],'eligible'))
        y=np.bincount(rep,weights=col(d,'reversal'),minlength=128)
        np.testing.assert_array_equal(col(d,'reversal'),col(d,'correct_before')*(col(d,'delay_capped')<=150))
        vals=subset(read('strict_curve'),method=name)
        hit=col(d,'correct_before').astype(bool)
        np.testing.assert_array_equal(col(vals,'success'),np.array([sum(hit&(col(d,'delay_capped')<=k)) for k in range(151)]))
        print(name,len(d),int(y.sum()),'correct last 20',int(col(d,'still_correct').sum()))
        if name=='four':
            ref=y
            keys=key
        else:
            assert keys==key
            diff=(ref-y)[boot].sum(1)/n[boot].sum(1)
            print('Paired, resampling entire streams',np.quantile(diff,[.025,.975]))
    tr,_,_,scale=bank()
    # The likelihood calculation precedes the resolution-dependent value table.
    m=Model6(tr,scale,q=2)
    for k,observation in [('slide',m.like[:,8,:,:,:]),('press',m.like[:,:,8,:,:])]:
        column={'slide':1,'press':2}[k]
        delta=float(abs(observation[...,0]-observation[...,column]).max())
        assert delta<1e-12
        print('Likelihood difference when channel is not observed:',k,delta)
    print('All checks passed')

if __name__=='__main__':
    main()
