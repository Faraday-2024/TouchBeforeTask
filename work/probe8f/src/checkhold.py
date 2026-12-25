"""Independent reserved outcomes and mismatch enumeration. Rebuild the final ridge with SVD."""
from audit import *
from collections import defaultdict
def main():
    users=rows('data/hold.csv');base=rows('data/trials.csv')
    with np.load('data/hold.npz')as f:h=f['wrench']
    with np.load('data/real.npz')as f:w=f['wrench']
    z={}
    for p in ['codes','ctrl_codes','hold_codes']:
        with np.load('results/'+p+'.npz')as f:z[p]={k:v.astype(float)for k,v in f.items()}
    assert not {r['sha256']for r in users}&{r['sha256']for r in base}
    for i,r in enumerate(users):assert r['wsha']==hashlib.sha256(h[i].tobytes()).hexdigest()
    with np.load('results/hold_predictions.npz')as f:pred=f['values']
    index=rows('results/hold_index.csv');detail=rows('results/hold_detail.csv')
    assert len(detail)==10800 and len(index)==len(pred)==1800
    def ids(rows):
        d={(r['surface'],int(r['mass']),r['dyn'],r['action']):int(r['id'])for r in rows}
        return d,set(k[:3]for k in d)
    old,grid=ids(base);new,poss=ids(users)
    sets=sorted(poss)
    assert len(sets)==28 and not poss&grid
    def y0(x):return np.stack([np.sqrt((x[:,:,i:i+3]**2).sum(-1)).max(1)for i in [0,3]],1)
    p0=y0(w);p1=y0(h)
    labels=np.array([m[0]for m in sets])
    counts=defaultdict(list)
    last=None
    for i,r in enumerate(index):
        f=int(r['fold']);u=int(r['first']);key=f"{f}.{r['method']}.{r['seed']}"
        if last!=f:
            last=f
            cfg=sorted([t for t in grid if t[0]!=r['surface']],key=lambda t:(t[0],t[1],['low','medium','high','max'].index(t[2])))
            j=np.array([[old[(*t,r[k])]for k in ['probe0','probe1']]for t in cfg])
            q=np.array([[new[(*t,r[k])]for k in ['probe0','probe1']]for t in sets])
            check(j.flatten(),z['codes']['idx_'+str(f)][:192])
            check(q.flatten(),z['hold_codes']['idx_'+str(f)])
            def gaps(x,g,p):return np.stack([p[x[(*t,r['option0'])]]-p[x[(*t,r['option1'])]]for t in g])
            src=gaps(old,cfg,p0);unit=abs(src).mean(0)
            goal=gaps(new,sets,p1)/unit
            X=w[j.flatten(),:64]
            sx=(X-X.mean((0,1)))/X.std((0,1)).clip(1e-8)
            v=np.diff(sx,axis=1)
            energy=np.column_stack([np.linalg.norm(v,axis=1)/np.sqrt(63),np.linalg.norm(v.reshape(192,-1),axis=1)/np.sqrt(63*6),np.linalg.norm(v,axis=2).max(1)])
        if r['seed']!='0' or r['method']=='energy':
            if r['method']=='energy':A=energy
            else:A=z['ctrl_codes'if r['method']=='rank_shuf'else 'codes'][key][:192]
            test=z['hold_codes'][key][u::2]
            check(svd(A[u::2],src,test)/unit,pred[i],key)
        for l,c in enumerate(sorted(set(labels))):
            ix=np.where(labels==c)[0]
            for j,task in enumerate(['first3','last3']):
                line=detail[i*6+l*2+j]
                assert line['held']==c and line['task']==task
                a=goal[ix,j];b=pred[i,ix,j]
                def penalty(q):return np.mean(abs(a)*((a*q<0)+.5*(q==0)))
                mismatch=np.mean([penalty(np.roll(b,k))for k in range(1,len(b))])
                check([penalty(b),mismatch],[float(line['cost']),float(line['mismatch'])])
                counts[(r['method'],task,c)].append([penalty(b),mismatch])
    for r in rows('results/hold_summary.csv'):
        a=np.array([np.mean(counts[r['method'],r['task'],s],0)for s in sorted(set(labels))])
        wt=np.array([sum(labels==v)for v in sorted(set(labels))])
        check([*a.mean(0),np.average(a[:,0],weights=wt)],[float(r[k])for k in ['cost','mismatch','weighted']])
    for r in rows('results/hold_checks.csv'):
        def arr(m,j):return np.array([np.mean(counts[m,r['task'],s],0)[j]for s in sorted(set(labels))])
        x=arr('rank',0)
        y=arr('rank',1) if r['control']=='mismatch' else arr(r['control'],0)
        check(float(r['gain']),np.mean(y-x))
        assert int(r['passed'])==int((y>x).sum()>=2 and y.mean()>x.mean())
    print('PASS: 112 withheld records, 1800 model/source/query settings, 10800 choice and wrong-record scores, 14 checks')
if __name__=='__main__':main()
