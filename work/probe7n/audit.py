"""Cross-check key claims using saved per-replicate outcomes only."""
import csv,math,re,hashlib
from pathlib import Path
from statistics import mean
from collections import Counter
root=Path(__file__).resolve().parent
def load(name):
    with (root/name).open(encoding='utf8')as f:return list(csv.DictReader(f))
def rows(name):return load('results/'+name+'.csv')
def near(x,y):
    if abs(x-y)>5.1e-7:raise ValueError((x,y))
def link_check(p):
    links=re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8'))
    for name in links:
        assert not name.startswith(('http','file:','/'))
        assert (p.parent/name).resolve().is_file(),name
    return len(links)
def main():
    links=sum(link_check(f)for f in list(root.rglob('*.md'))+[root.parent.parent/'outputs'/'07N-它学到的是恢复时间还是检查习惯.md'])
    print('Links validated',links)
    p=rows('persistence')
    z=[r for r in p if r['source']=='learn']
    assert len(z)==1024*48
    last=[r for r in z if int(r['episode'])==48]
    assert sum(int(r['count'])==0 for r in last)==865
    assert sum(int(r['count'])==0 and int(r['episode'])==24 for r in z)==785
    assert all(int(q['equal_path'])==1 for q in rows('twins')if q['source']=='learn')
    for a,b,target in [('learn','learn',.033346),('learn','band',.034084),('band','learn',.019710),('band','band',.020866)]:
        near(mean(float(r['loss'])for r in rows('cross')if r['source']==a and r['deploy']==b),target)
    print('865 stop events, twins and all four crossed cells verified')
    focus=('early','late','split','center')
    sets=rows('stop')
    for h,fix,n,t in [('8',44,.025368,.025488),('96',48,.022256,.022255)]:
        sub=[r for r in sets if r['horizon']==h and r['world'] in focus]
        def group(name):return [r for r in sub if r['policy']==name]
        assert all(int(r['checks'])==fix for r in group('fixed'))
        assert Counter(r['checks'] for r in group('self'))==Counter(r['checks']for r in group('within'))
        near(mean(float(r['total']) for r in group('self')),n)
        near(mean(float(r['total']) for r in group('fixed')),t)
    print('Matched stopping fees verified')
    end=rows('endpoint_observed')
    for w,truth in [('repair',(508,509,505)),('meter',(508,7,7)),('shared',(508,509,505))]:
        g=[(int(r['ordinary_alarm']),int(r['reference_alarm'])) for r in end if r['world']==w]
        assert len(g)==512
        assert (sum(a for a,b in g),sum(b for a,b in g),sum(a*b for a,b in g))==truth
    print('Sequential detection counts verified')
    control=[r for r in load('extra/control.csv') if r['world']in ('early','late','sooner','later')]
    for m,t in [('decay',.026659),('all_decay',.026678),('freeze',.026937),('original',.030708)]:
        g=[r for r in control if r['policy']==m]
        assert len(g)==384*4
        near(mean((6*float(r['train'])+float(r['deploy']))/7 for r in g),t)
        if m=='decay':
            assert sum(int(r['reopen'])for r in g)==318
            assert sum(int(r['stopped'])for r in g)==330
    print('Control point estimates verified')
    raw=list((root/'results').glob('*.csv'))+list((root/'extra').glob('*.csv'))
    assert len(raw)==41
    logs=(root/'logs/replay.txt').read_text(encoding='utf8')+(root/'logs/control2.txt').read_text(encoding='utf8')
    for f in raw:
        if f.name!='calibration.csv':assert hashlib.sha256(f.read_bytes()).hexdigest()in logs
    print('Results matched against complete replay hashes')
if __name__=='__main__':main()
