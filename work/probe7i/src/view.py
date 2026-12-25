from pathlib import Path
import csv,json,sys
rows=list(csv.DictReader(Path('results/recovery.csv').open(encoding='utf8')))
data=[]
keys=['wait_discord','offer_discord','learn','offer_paid','learn_paid']
for name in ['stay','instant','jitter','relapse']:
    item=next(x for x in rows if x['group']==name)
    assert abs(float(item['gain'])-float(item['wait_discord'])+float(item['offer_discord']))<1e-9
    data.append([float(item[k]) for k in keys])
for name,weights in [('even',[.25]*4),('rare',[.7,.1,.1,.1])]:
    item=next(x for x in rows if x['group']==name)
    for i,k in enumerate(keys):
        assert abs(float(item[k])-sum(w*row[i] for w,row in zip(weights,data)))<1e-9
template=Path('docs/view.html').read_text(encoding='utf8')
assert template.count('__DATA__')==1
effects={}
records=list(csv.DictReader(Path('diagnostics/duration_paired.csv').open(encoding='utf8')))
for m in ['gain','gain_keep','equal_fee']:
    g=[]
    for d in ['8','24','48','95','95-8']:
        r=next(x for x in records if x['group']=='paid_by_40' and x['metric']==m and x['length']==d)
        v=[float(r[k]) for k in ['diff','lo','hi']]
        assert d=='95-8' or -.7<v[1]<v[0]<v[2]<.7
        g.append(v)
    effects[m]=g
assert template.count('__DURATION__')==1
page=template.replace('__DATA__',json.dumps(data)).replace('__DURATION__',json.dumps(effects)).encode('utf8')
target=Path('../../outputs/07i-interactive.html')
if '--verify' in sys.argv:
    assert target.read_bytes()==page
    print('Identical HTML',len(page))
else:
    with target.open('xb') as f:f.write(page)
