"""Exploratory after unblinding. Same frozen choices. No network or policy fitting."""
import csv, numpy as np
from pathlib import Path
def read(path):
    with open(path,encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    sc=read('results/scenario.csv')
    with np.load('results/decision.npz',allow_pickle=False) as f:x=f['values']
    assert x.shape==(1560,2,24,7)
    names=sorted({r['surface'] for r in sc})
    out=[]
    for taskname,j in [('first3',0),('last3',1)]:
        for surface in ['all']+names:
            q=[k for k,r in enumerate(sc) if r['method']=='future' and (surface=='all' or r['surface']==surface)]
            y,first,both,est,_,low,high=np.moveaxis(x[q,j],2,0)
            a=(abs(y)-np.sign(first)*y)/2
            b=(abs(y)-np.sign(both)*y)/2
            want=est>.05
            # Diagnostic uses the complete unlabelled 24-row block and same number of requests.
            # Where absolute margins tie at the kth position, split that slot uniformly.
            absolute=abs(first)
            n=want.sum(axis=1,keepdims=True)
            kth=np.take_along_axis(np.sort(absolute,axis=1),np.maximum(0,n-1),axis=1)
            lt=absolute<kth
            eq=absolute==kth
            frac=(n-lt.sum(axis=1,keepdims=True))/eq.sum(axis=1,keepdims=True)
            margin=lt+eq*frac
            assert np.allclose(margin.sum(axis=1,keepdims=True),n)
            row=dict(task=taskname,surface=surface,stop=a.mean(),active=(a+want*(b-a+.05)).mean(),
                     margin=(a+margin*(b-a+.05)).mean(),rate=want.mean(),
                     estimated=est[want].mean(),actual=(a-b)[want].mean(),net=(a-b)[want].mean()-.05,
                     helpful=((a-b)[want]>.05).mean(),harmful=((a-b)[want]<0).mean(),
                     same=((a-b)[want]==0).mean(),missed=(a-b)[~want].mean(),
                     low_gross=(a-b)[low>0].mean(),high_gross=(a-b)[high>0].mean())
            ref=[r for r in read('results/choice_surfaces.csv') if r['method']=='future' and r['task']==taskname and float(r['price'])==.05 and (surface=='all' or r['surface']==surface)]
            assert np.allclose([row['active'],row['rate'],row['stop']],[np.mean([float(r[k])for r in ref])for k in ('cost','rate','stop')])
            assert np.isclose(row['stop']-row['active'],row['rate']*row['net'])
            out.append(row)
            print(taskname,surface,*[f'{v:.5f}' for v in list(row.values())[2:]])
    path=Path('docs/utility.csv')
    if path.exists():
        old=read(path)
        assert len(old)==len(out)
        for a,b in zip(old,out):
            for k in b:assert (a[k]==b[k] if type(b[k])==str else np.isclose(float(a[k]),b[k]))
    else:
        with path.open('x',newline='',encoding='utf8')as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]))
            w.writeheader();w.writerows(out)
if __name__=='__main__':main()
