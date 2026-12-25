"""Build a single offline interactive reader from the scored tables."""
from core import *
import json,sys
def main():
    files={'pair':'pairs_by_surface','curve':'purchase_summary','trial':'writer_summary','diag':'diagnostic','total':'pairs_summary'}
    d={}
    for k,f in files.items():
        rows=read('results/'+f+'.csv')
        if k=='diag':rows=[r for r in rows if r['group']=='fold']
        d[k]=rows
    assert [len(d[k]) for k in ['pair','curve','trial','diag','total']]==[160,20,36,12,16]
    assert all(float(r['rate'])>0 or r['rule']=='margin'for r in d['curve'])
    html=Path('src/view.html').read_text(encoding='utf8').replace('__SCORES__',json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    with open(sys.argv[1],'x',encoding='utf8',newline='\n')as f:f.write(html)
    print('PASS packed',len(html),'chars')
if __name__=='__main__':main()
