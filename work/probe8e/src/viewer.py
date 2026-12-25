"""Create the offline 08E explorer. The direct neural example is a single fixed seed."""
import numpy as np, json, csv
from pathlib import Path
from audit import data,read,check
from replicate import ridge,factors,scale
def build():
    m,tgt,early,late,_=data()
    a=np.array([int(r['action']=='rotation')for r in m])
    time=np.array([float(r['start'])for r in m])
    y=np.array([r['content']for r in m])
    with np.load('data/real.npz')as z:
        x=np.stack([np.bincount(z['index'+str(i)]//(2944*8),weights=z['value'+str(i)],minlength=18)[2:10]/8 for i in range(300)])
    diff=late-early[:,0,None]
    centered=x-x.mean(1,keepdims=True)
    sets={}
    lin=read('results/linear.csv')
    diag=read('results/diag.csv')
    with np.load('results/codes.npz')as codes,np.load('results/heads.npz')as heads:
        for i,group in enumerate(sorted(set(y))):
            for k in [0,1]:
                q=np.flatnonzero((y==group)&(a==k))
                q=q[time[q].argsort()]
                for src in [0,1]:
                    f=3*i+src
                    s=np.flatnonzero((y!=group)&(a==src))
                    key=f'{f}.residual.37'
                    for model in ['linear','network']:
                        if model=='linear':
                            p=ridge(x,diff,s,q)
                            rec=np.stack([ridge(np.delete(x,j,1),x[:,j],s,q[4:])for j in range(8)],1)
                            rec-=rec.mean(1,keepdims=True)
                            source=[r for r in lin if r['fold']==str(f) and r['action']==str(k)]
                            names=['ridge','ridge_mask','ridge_gate1','ridge_gate4']
                        else:
                            p=heads[key][q].astype(float)
                            rec=ridge(codes[key].astype(float),centered,s,q[4:])
                            source=[r for r in diag if r['fold']==str(f) and r['action']==str(k)and r['seed']=='37']
                            names=['memory','self','gate1','gate4']
                        w=factors(rec,centered[q[4:]])
                        w1=scale(p[:1],diff[q[:1]])
                        w4=scale(p[:4],diff[q[:4]])
                        out=diff[q[4:]]
                        for name,factor in zip(names,[np.ones(26),w,np.repeat(w1,26),np.repeat(w4,26)]):
                            cost=np.mean((out-p[4:]*factor[:,None])**2)/np.mean(out**2)
                            ref=next(float(r['ratio'])for r in source if r['method']==name)
                            check(ref,cost,name)
                        def arr(mat):return np.round(mat,7).tolist()
                        sets[f'{i}{k}{src}{model}']=dict(x=arr(x[q[4:]]),y=arr(late[q[4:]]),p=arr(p[4:]),w=arr(w),a=w1,b=w4)
    assert len(sets)==40
    return sets
if __name__=='__main__':
    import sys
    page=Path('src/view.html').read_text('utf8')
    assert page.count('DATA_MARKER')==1
    out=Path(sys.argv[1]if len(sys.argv)>1 else 'results/08e.html')
    with out.open('x',encoding='utf8',newline='\n')as f:f.write(page.replace('DATA_MARKER',json.dumps(build(),ensure_ascii=False,separators=(',',':'))))
    print('40 settings, 160 score comparisons verified',out.stat().st_size)
