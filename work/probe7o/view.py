from pathlib import Path
import json,sys,os
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root/'src'))
from common import *
dest=root.parent.parent/'outputs'/'07o-interactive.html'
dest.parent.mkdir(exist_ok=True)
def take(name,fields,plans,worlds):
    ans={}
    for r in read(name):
        if r['world'] in worlds and r['policy'] in plans:
            ans.setdefault(r['world'],{})[r['policy']]=[float(r[z])for z in fields]
    return ans
a,b=map(pmf,calib())
data=dict(signal=list((a-b)/(a+b)),
          price=take('fine_mean',['task','check','loss','error'],['fine','strata','threshold'],['main','stable','slow','medium','fast']),
          anchor=take('ref_mean',['loss','postCost','checks','wrong','accept','old'],[m+h for m in ('adopt','plan','guard','fixed','ratio','keep') for h in ('128','4096')],['main','real','fake','shared','stable','weak']),
          trace=[[int(r['state']),round(float(r['b']),6),round(float(r['h']),6),int(r['check'])] for r in read('live_trace')])
content=(root/'docs/template.html').read_text(encoding='utf8').replace('/*DATA*/',json.dumps(data,separators=(',',':'))).encode('utf8')
if dest.exists():assert dest.read_bytes()==content
else:dest.write_bytes(content)
print(dest.name,len(content))

