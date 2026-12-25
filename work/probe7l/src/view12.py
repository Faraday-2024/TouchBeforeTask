from pathlib import Path
import csv,json,sys
base=Path('../../outputs/07l-interactive.html')
rows=list(csv.DictReader(open('results/reuse_summary.csv')))
data={}
for row in rows:
    group=row['group']
    data.setdefault(group,{})[row['policy']]={k:float(row[k]) for k in
        ('loss','error','fee','net_A','alarm','detected','delay') if row[k]!=''}
for label in data['mixture']:
    for key in ('loss','fee','error','net_A'):
        assert abs(data['mixture'][label][key]-.5*(data['swap'][label][key]+data['missing'][label][key]))<1.e-11
html=Path('docs/view.html').read_text(encoding='utf-8').replace('__VALUES__',json.dumps(data,separators=(',',':'))).encode('utf8')
if '--verify' in sys.argv:assert base.read_bytes()==html
else:
    with base.open('xb') as f:f.write(html)
print('All weights at 50% agree with the raw mixture.',len(rows),'rows')

