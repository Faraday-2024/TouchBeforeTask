"""Build a self-contained interactive comparison, using saved data only."""
import sys,json,csv
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(p):
    with (root/p).open(encoding='utf-8') as f:return list(csv.DictReader(f))
C={}
for r in rows('extra/control_mean.csv'):
    if r['world']not in ('stable','shift','brief','constant'):continue
    C.setdefault(r['world'],{})[r['policy']]=[float(r[j])for j in ['total','checks','reopen','wrong','miss','alarm']]
S={}
for r in rows('results/stop_mean.csv'):
    if r['world'] in ('main','new','later','sooner'):S.setdefault(r['horizon']+r['world'],{})[r['policy']]=[float(r[j])for j in ('total','checks','deploy')]
I={}
for r in rows('results/stop_paired.csv'):
    if r['metric']=='total':I.setdefault(r['horizon']+r['world'],{})[r['other']]=[float(r[j])for j in ['gain','low','high']]
P={}
for r in rows('results/profile.csv'):
    if r['policy']in ('learn','band')and r['world']in ('early','late','center','split')and r['phase']=='0':
        P.setdefault(r['world'],{}).setdefault(r['policy'],[]).append([float(r[j])for j in ['true_rate','average_pred','check_rate']])
payload=json.dumps(dict(C=C,S=S,I=I,P=P),ensure_ascii=False,separators=(',',':'))
dest=root.parent.parent/'outputs'/'07n-interactive.html'
dest.parent.mkdir(exist_ok=True)
content=(root/'docs/template.html').read_text(encoding='utf8').replace('/*DATA*/',payload)
if dest.exists():assert dest.read_bytes()==content.encode('utf8')
else:dest.write_bytes(content.encode('utf8'))
print(dest,len(content))

