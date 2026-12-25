"""Independent SVD and loss audit using only CSV & sampled records, no imports from the fitting pipeline."""
import itertools,csv,hashlib,sys
from pathlib import Path
import numpy as np
def rows(fn):
    with open(fn,encoding='utf8')as f:return list(csv.DictReader(f))
def check(x,y,msg=''):
    if not np.allclose(x,y,rtol=2e-6,atol=2e-8,equal_nan=True):raise ValueError((msg,x,y))
def svd(X,Y,Q,lam=1):
    mu=X.mean(0);scale=X.std(0).clip(1e-8);bias=Y.mean(0)
    u,s,v=np.linalg.svd((X-mu)/scale,full_matrices=False)
    return bias+(((Q-mu)/scale@v.T)*(s/(s*s+lam)))@(u.T@(Y-bias))
def main():
    for line in Path('docs/inputs.sha256').read_text().splitlines():
        h,f=line.split('  ');assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    r=rows('data/trials.csv');cat=rows('docs/fera_index.csv')
    with np.load('data/real.npz',allow_pickle=False)as z:
        w=z['wrench'];s=z['suction'];ix=z['index']
    assert len(r)==480 and len(set(x['sha256']for x in r))==480
    labels=np.array([x['surface']for x in r]);moves=np.array([x['action']for x in r])
    points=set()
    for i,row in enumerate(r):
        p=cat[int(row['idx'])]
        assert p['crc']==row['crc'] and p['name']==row['name']
        a,b,c,_,_,d,_=Path(p['name']).stem.split('_')
        assert (a,b,c,d)==(row['surface'],row['action'],row['mass']+'g',row['dyn'])
        points.add((a,b,c,d))
        assert hashlib.sha256(w[i].tobytes()).hexdigest()==row['wsha'] and hashlib.sha256(s[i].tobytes()).hexdigest()==row['ssha']
        n=int(row['samples']);start=n//20
        assert list(ix[i])==[start+round((n-2*start-1)*k/127)for k in range(128)]
    assert len(points)==480
    detail=rows('results/episodes.csv')
    cases={(q['sensor'],q['surface'],q['source'],q['target']):q for q in rows('results/main.csv')}
    assert len(cases)==160 and len(detail)==3840
    ep={(q['sensor'],q['source'],int(q['row'])):q for q in detail}
    assert len(ep)==3840
    fields=['carry','prior','ridge','check','shuffle']
    n=0
    for sensor,raw in [('wrench',np.sqrt(np.square(w[:,:,:3]).sum(2))),('suction',s)]:
        x=raw[:,:64].reshape(480,8,8).mean(-1)
        y=raw[:,64:].reshape(480,8,8).mean(-1)-x.mean(1,keepdims=True)
        for held,src,tgt in itertools.product(sorted(set(labels)),sorted(set(moves)),sorted(set(moves))):
            j=(held,src,tgt);cell=cases[(sensor,*j)]
            train=(labels!=held)&(moves==src)
            t=np.where((labels==held)&(moves==tgt))[0]
            assert train.sum()==96 and len(t)==24
            pred=svd(x[train],y[train],x[t])
            approx=[]
            for k in range(8):
                features=x[:,np.arange(8)!=k]
                approx.append(svd(features[train],x[train,k],features[t]))
            weight=[]
            for u,b in zip(np.asarray(approx).T,x[t]):
                v=u-u.mean()
                weight.append(min(1,max(0,v@(b-b.mean())/(v@v)))if v@v>1e-15 else 0.)
            wt=np.array(weight)
            cost=lambda h:np.mean((h-y[t])**2,1)
            losses=[cost(0.),cost(y[train].mean(0)),cost(pred),cost(wt[:,None]*pred),np.mean([cost(ww*pred)for ww in wt],0)]
            for i,d in enumerate(t):
                one=ep[sensor,src,d]
                check([float(one[f])for f in fields]+[float(one['weight'])],[l[i]for l in losses]+[wt[i]],j)
            avg=[l.mean()for l in losses]
            check([float(cell[f])for f in fields]+[float(cell['weight'])],avg+[wt.mean()],j)
            if avg[0]>0:check([float(cell[f+'_r'])for f in fields],np.array(avg)/avg[0],j)
            n+=1
    print('PASS: 480 unique file/condition keys and array hashes, 160 blocks, 3840 rowwise predictions and permutation expectations')
    for r0 in rows('results/criteria.csv'):
        h=[q for q in cases.values()if q['sensor']==r0['sensor'] and q['case']==r0['case']]
        def vals(k):return np.array([float(q[k])for q in h])
        def wins(k):return int((vals('check')<vals(k)).sum())
        def surf(k,suffix):
            return sum(sum(float(q['check'+suffix])-float(q[k+suffix])for q in h if q['surface']==l)<0 for l in sorted(set(labels)))
        assert wins('carry')==int(r0['vs_carry'])and wins('ridge')==int(r0['vs_ridge'])
        ok=bool((vals('carry')>0).all())
        if r0['case']=='new':
            risk=ok and wins('ridge')>=45 and surf('ridge','_r')==5
            pos=risk and vals('check_r').mean()<1 and vals('check').sum()<vals('carry').sum()and surf('carry','_r')>=4
            assert (int(risk),int(pos))==(int(r0['risk']),int(r0['positive']))
        else:assert int(ok and wins('carry')>=15 and vals('check').sum()<vals('carry').sum())==int(r0['kept'])
    print('PASS: both sensors and all primary decisions')
if __name__=='__main__':main()
