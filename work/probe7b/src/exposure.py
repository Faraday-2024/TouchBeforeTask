"""Descriptive only: how many of the extra reads were in each type of context?"""
from test_channels import *
import csv

def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    w=World(te,m,scale,128,TEST_SEED)
    root=Path('diagnostics')
    rows=[]
    for case in ('rev_s','rev_p'):
        with open('results/scores_'+case+'.csv') as f:
            ref=[r for r in csv.DictReader(f) if r['method']=='sign' and r['plan']=='suspect']
        start,k=setup(w,m,case)
        tape,y,_=collect(m,w.obs[...,0],w.read,w.feedback,w.which)
        delta=np.arange(T)[:,None]-start
        keep=(delta>=0)&(delta<384)&(tape[...,8]==k)
        np.testing.assert_array_equal(keep.sum(0),[int(r['extra_focus']) for r in ref])
        code=tape[...,0]
        x=tape[...,9]
        sign=-np.sign(m.pred[k,code,x%8]-m.avg[code])*np.sign(y-m.avg[code])
        for c in [-1,0,1,2,3]:
            q=keep if c<0 else keep&(code==c)
            r=dict(case=case,code=c,reads=int(q.sum()),fraction=q.sum()/keep.sum(),score=sign[q].mean())
            rows.append(r)
            print(r)
    with (root/'exposure.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
