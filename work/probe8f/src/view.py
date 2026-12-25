"""Create an offline dashboard of the observed aggregated test results only."""
from pathlib import Path
import json,sys,csv
from collections import defaultdict
def table(n):
    with open(f'results/{n}.csv',encoding='utf8')as f:return list(csv.DictReader(f))
def select(r,*k):return [round(float(r[i]),8)for i in k]
labels=['3D-print-rough','3D-print-smooth','cardboard','foam','plastic-film']
def build():
    primary=defaultdict(list);policy=defaultdict(list);reserve=defaultdict(list)
    for r in table('main'):
        key='|'.join(r[i]for i in ['sensor','source','target'])
        primary[key].append([labels.index(r['surface']),*select(r,'ridge_r','check_r','weight')])
    for r in table('choice_surfaces'):
        key='|'.join([r['task'],r['method'],str(round(float(r['price'])*100))])
        policy[key].append([labels.index(r['surface']),*select(r,'stop','cost','always','uniform','rate','mismatch')])
    for r in table('hold_surface'):
        key='|'.join([r['task'],r['method']])
        reserve[key].append([['grit-120','grit-320','sinusoidal-xy-union'].index(r['held']),*select(r,'cost','mismatch')])
    assert len(primary)==32 and len(policy)==120 and len(reserve)==28
    for v in [primary,policy,reserve]:
        for h in v.values():
            h.sort()
            assert [t[0]for t in h]==list(range(3 if v is reserve else 5))
    for s in table('choice_summary'):
        key='|'.join([s['task'],s['method'],str(round(float(s['price'])*100))])
        assert abs(sum(r[2]for r in policy[key])/5-float(s['cost']))<1e-7
    template=Path('src/view.html').read_text(encoding='utf8')
    return template.replace('DATA_MARKER',json.dumps([primary,policy,reserve],separators=(',',':'),allow_nan=False))
if __name__=='__main__':
    f=Path(sys.argv[1]if len(sys.argv)>1 else 'results/08f.html')
    with f.open('x',encoding='utf8',newline='\n')as out:out.write(build())
    print('verified 32 motion pairs, 120 decision and 28 held settings',f.stat().st_size)
