"""Build the offline interactive note from archived tables. No network calls."""
import json,sys,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'src')
from common import *
def convert(name,fields,labels=()):
    return [[r[k] if k in labels else float(r[k]) for k in fields.split()] for r in read(name)]
a,b=map(pmf,calib())
data=dict(
    menu=[row for row in convert('menu','n h price alpha first margin256') if row[0]==96 and row[3]>0],
    track=convert('trace','episode g d margin read check y z'),
    offers=convert('offers','channels dead horizon n gain fullPair'),
    prices=convert('prices','block stuck fee old slot instrument n gain'),
    strong=convert('strong_mean','world policy loss task fee alarm solved anchor found changed',('world','policy')),
    ci=convert('strong_paired','world other metric gain low high',('world','other','metric')),
    s=((a-b)/(a+b)).tolist())
template=Path('docs/template.html').read_text(encoding='utf8')
assert template.count('@@DATA@@')==1
page=template.replace('@@DATA@@',json.dumps(data,ensure_ascii=False,separators=(',',':')))
out=Path('../../outputs/07p-interactive.html')
out.write_text(page,encoding='utf8',newline='\n')
print('local HTML',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
