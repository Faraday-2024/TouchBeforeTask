"""Small offline checks, standard library only. Run in extracted directory."""
from pathlib import Path
import csv,math,hashlib
from statistics import mean
def rows(name):
    with Path('results',name+'.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def check(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1.e-9),(a,b)
def main():
    if Path('SHA256SUMS').exists():
        for row in Path('SHA256SUMS').read_text(encoding='utf-8').splitlines():
            h,name=row.split('  ',1)
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
    data=rows('by_rep')
    summary=rows('summary')
    assert len(summary)==117 and len(data)==16*len(summary)
    for item in summary:
        batch=[q for q in data if all(item[k]==q[k] for k in ('w','fmt','method','cost'))]
        assert len(batch)==16
        for k in ('regret','fee','total','touches','none','two','slide','press'):
            check(item[k],mean(float(z[k]) for z in batch))
        check(item['total'],float(item['regret'])+float(item['fee']))
        check(item['fee'],float(item['cost'])*float(item['touches']))
        check(1,float(item['none'])+float(item['slide'])+float(item['press']))
        check(item['touches'],1-float(item['none'])+float(item['two']))
    mainrows={z['method']:float(z['total']) for z in summary if z['fmt']=='1' and z['w']=='0.5' and z['cost']=='0.08'}
    for a,b,k in [('stop','one','stop_minus_one'),('pre','two','open_minus_two')]:
        check(mean(float(r[k]) for r in rows('contrasts')),mainrows[a]-mainrows[b])
    print('total conditional losses', {k:round(mainrows[k],6) for k in ['stop','slide_only','press_only','one','pre','two']})
    bank=rows('bank')
    assert [sum(int(float(x['split']))==j for x in bank) for j in range(3)]==[576,576,1024]
    branches=rows('branches')
    for a,b in {(x['left'],x['right']) for x in branches}:
        check(sum(float(x['probability']) for x in branches if x['left']==a and x['right']==b),1.)
    h=rows('heuristics')
    check(next(x['total'] for x in h if x['name']=='expected_value'),mainrows['one'])
    r=rows('robot_folds')
    for a in rows('robot_summary'):
        z=[b for b in r if all(a[k]==b[k] for k in ('robot','task','method','bins','offset'))]
        assert len(z)==3 and sum(int(x['queries']) for x in z)==67500
        check(a['total'],mean(float(x['regret'])+float(x['fee']) for x in z))
    for a in rows('robot_paired'):
        check(a['saving'],float(a['stop'])-float(a['active']))
    data=rows('stream_blocks')
    assert len(data)==32*48*5*2
    for s in rows('stream'):
        z=[b for b in data if b['scenario']==s['scenario'] and b['method']==s['method']]
        assert len(z)==32*48
        for a in z:
            check(a['total'],float(a['regret'])+.08*sum(float(a[k]) for k in ['slide','press','audit']))
        check(s['total'],mean(float(a['total']) for a in z))
        if s['scenario']=='shift' and s['method'] in ('selected','audit02'):
            never=sum(not any(float(a['slide']) for a in z if int(a['rep'])==i and a['phase']=='2') for i in range(32))
            print(s['method'],'no goal-directed slide after recovery',never)
    print('simulation summaries',len(summary),'robot fold records',len(r),'stream blocks',len(data),'all checks passed')
if __name__=='__main__':
    main()
