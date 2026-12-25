from pathlib import Path
import csv,json,sys
rows=list(csv.DictReader(Path('diagnostics/twins_summary.csv').open(encoding='utf8')))
data=[]
for tag in ['P','R','L']:
    row=next(x for x in rows if x['world']==tag and x['group']=='all')
    gains=[float(row['none_cost'])-float(row[key+'_cost']) for key in ['none','early','late','both']]
    data.append(gains+[float(row['none_any_daily'])])
template=Path('docs/view.html').read_text(encoding='utf8')
assert template.count('__DATA__')==1
page=template.replace('__DATA__',json.dumps(data)).encode('utf8')
target=Path('../../outputs/07h-interactive.html')
if '--verify' in sys.argv:
    assert target.read_bytes()==page
    print('Identical HTML',len(page))
else:
    with target.open('xb') as f:f.write(page)
print('Two-state break-even',-data[0][1]/(data[1][1]-data[0][1]))

