from core13 import *
import json
base=Path('../../outputs/07m-interactive.html')
data=[]
grids=rows('live_grid');summary=rows('live_summary')
for r in rows('grid_check'):
    f,d=float(r['rate']),float(r['d'])
    s=next(x for x in summary if float(x['rate'])==f and x['policy']=='plan' and x['group']==('weak' if d==.16 else 'strong'))
    grid=[x for x in grids if float(x['rate'])==f and float(x['d'])==d]
    assert len(grid)==2001
    for t in range(5000):
        i=round((1-(1-2/512)**t)*1000)
        x=grid[i]
        if int(x['probe']) or int(x['release']):break
    assert t<4999
    data.append(dict(f=f,d=d,t=t,level=min(float(a['p']) for a in grid if int(a['probe']) or int(a['release'])),mode='先买旁路读数' if int(x['probe']) else '试着解除保护',
        n=float(s['probe']),nat=float(s['natural']),loss=float(s['loss'])))
html=Path('docs/view.html').read_text(encoding='utf8').replace('__DATA__',json.dumps(data,ensure_ascii=False)).encode('utf8')
if '--verify' in sys.argv:assert base.read_bytes()==html
elif '--update-label' in sys.argv:
    assert base.exists();base.write_bytes(html)
else:
    with base.open('xb') as f:f.write(html)
print('first actions',data)

