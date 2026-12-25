"""Recreate two independent slopes from sparse tactile data without the training or scoring modules."""
from audit import *
from pathlib import Path
import re
def main():
    r=rows('data/trials.csv')
    c=np.array([m['content']for m in r])
    a=np.array([int(m['action']=='rotation')for m in r])
    t=np.array([float(m['start'])for m in r])
    scores=rows('results/probe.csv')
    assert len(scores)==700
    with np.load('data/real.npz')as x:
        sparse=[(x['index'+str(i)],x['value'+str(i)])for i in range(300)]
    with np.load('results/memory.npz')as mem:
        for f,held in enumerate(itertools.combinations(sorted(set(c)),2)):
            src=~np.isin(c,held)
            mask=np.zeros(2944,dtype=bool)
            mask[mem[f'keep_{f}']]=True
            g=np.array([np.bincount(idx//2944,weights=v*mask[idx%2944],minlength=144) for idx,v in sparse])[:,16:]
            idx=np.lexsort((t,c))
            for row in scores:
                if int(row['fold'])!=f:continue
                s=src&(a==int(row['action']))
                q=idx[(~src&(a==int(row['action'])))[idx]]
                assert len(q)==60
                if row['method']!='carry':
                    d=mem['_'.join([row['method'],str(f),row['seed']])].astype(float)
                    for j in (0,1):d[a==j]-=d[src&(a==j)].mean(0)
                    d/=np.maximum(d[src].std(0),1e-6)
                    X=d[s]
                for name,fun in [('level',np.mean),('variation',np.std)]:
                    y=fun(g[:,64:],axis=1)
                    if row['method']=='carry':p=fun(g[q,:64],axis=1)
                    else:
                        mu=y[s].mean()
                        w=np.linalg.solve(X.T@X+np.eye(8),X.T@(y[s]-mu))
                        p=mu+d[q]@w
                    check(val(row,name),np.mean((p-y[q])**2)/np.var(y[s]))
                    check(val(row,'order_'+name),.5+.5*np.mean(np.sign(np.diff(p)[::2]*np.diff(y[q])[::2])))
    hashes=0
    for j in [82604,82607,82608,82611]:
        for h,fn in re.findall(r'([a-f0-9]{64})  (results/\S+)',Path(f'logs/{j}.out').read_text('utf8')):
            assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==h,fn
            hashes+=1
    assert hashes==13
    print('PASS: 700 rows from sparse totals, two separate scalar outcomes and adjacent order checks, 13 remote file hashes.')
if __name__=='__main__':main()
