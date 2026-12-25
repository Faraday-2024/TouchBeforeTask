"""Post-design exploration of trial-to-trial fluctuations, never paired across motions."""
from common import *
from collections import defaultdict
def main():
    rows,y,a,c=meta()
    t=np.array([float(x['start']) for x in rows])
    z=outcome()
    pred=defaultdict(list)
    records=[]
    with np.load('results/memory.npz',allow_pickle=False)as mem:
        for f,s,u,tr,te in split(y,a,c):
            for method in trained+simple:
                for sd in (seeds if method in trained else [0]):
                    x=standardize(mem[f'{method}_{f}_{sd}'],tr,a)
                    for k in [0,1]:
                        sel=tr[a[tr]==k]
                        X=x[sel];v=z[sel];q=v-v.mean()
                        w=X.T@np.linalg.solve(X@X.T+np.eye(len(sel)),q)
                        for group in [s,u]:
                            idx=te[(y[te]==group)&(a[te]==k)]
                            idx=idx[np.argsort(t[idx])]
                            i,j=idx[::2],idx[1::2]
                            sign=np.sign((x[j]-x[i])@w)*np.sign(z[j]-z[i])
                            for i0,j0,hit in zip(i,j,(sign+1)/2):
                                pred[(method,k,group,i0,j0)].append(hit)
    summary=[]
    for (method,k,group,i,j),v in pred.items():
        assert len(v)==(12 if method in trained else 4)
        records.append(dict(method=method,action=k,content=group,first=i,second=j,gap=t[j]-t[i],observed=z[j]-z[i],score=np.mean(v)))
        if method=='blank':
            records.append(dict(method='later',action=k,content=group,first=i,second=j,gap=t[j]-t[i],observed=z[j]-z[i],score=(1+np.sign(z[j]-z[i]))*.5))
    assert len(records)==2400
    for method in trained+simple+['later']:
        for k in [0,1]:
            h=[r for r in records if r['method']==method and r['action']==k]
            assert len(h)==75
            summary.append(dict(method=method,action=k,mean=np.mean([r['score']for r in h]),
                                **{s:np.mean([r['score'] for r in h if r['content']==s])for s in c}))
        print(method,round(summary[-2]['mean'],4),round(summary[-1]['mean'],4))
    savecsv('results/pairs.csv',records)
    savecsv('results/local.csv',summary)
if __name__=='__main__':main()
