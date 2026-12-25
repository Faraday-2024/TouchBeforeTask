from value import *
from itertools import islice
def load():
    means={(r['world'],r['prior'],r['policy']):r for r in read('means')}
    x={}
    with Path('results/raw.csv').open(encoding='utf8')as f:
        header=next(f).strip().split(',')
        for coord in means:
            group=list(islice(f,4096))
            assert len(group)==4096 and tuple(group[0].split(',')[:3])==coord
            a=np.array([[float(v)for v in row.split(',',8)[4:8]]for row in group])
            assert np.max(abs(a[:,0]-a[:,1]-a[:,2]))<1e-12
            assert np.max(abs(a[:,2]*32-a[:,3]*1.5))<1e-12
            assert np.max(abs(a.mean(0)-np.array([float(means[coord][k])for k in header[4:8]])))<1e-12
            x[coord]=a
        assert not next(f,None)
    return x
def main():
    x=load()
    data=[];vectors=[]
    def pair(w,base,a,b,c):
        u,v=x[w,base,a],x[w,b,c]
        for i,k in enumerate(('loss','task','fee','count')):
            d=v[:,i]-u[:,i]
            data.append(dict(world=w,prior=base,otherPrior=b,method=a,other=c,metric=k,gain=d.mean()))
            vectors.append(d)
    for w in ['E','B','dead','early','late','latest','pulse','twice','spoof']:
        for name in ['E','B']:
            for p in ['roll','last','gate','clock','random','log','protect','blind','geometric','shuffle']:
                pair(w,name,'full',name,p)
            for p in ['shuffle','geometric']:assert np.array_equal(x[w,name,'full'][:,3],x[w,name,p][:,3])
        pair(w,'B','full','E','full')
    # Resampling identifiers. All tests reuse the same resampling draws.
    rng=np.random.default_rng(1919101);vectors=np.array(vectors).T
    n=4096;delta=[]
    for i in range(40):
        w=rng.multinomial(n,np.ones(n)/n,250).astype(float)/n
        delta.append(w@vectors)
    lower,upper=np.quantile(np.vstack(delta),[.025,.975],axis=0)
    for r,lo,hi in zip(data,lower,upper):
        r.update(low=lo,high=hi)
        if r['metric']=='loss' and (r['world']==r['prior'] and r['other'] in ('full','gate','roll','last','log','clock','blind','shuffle','geometric') or (r['world'] in ('late','dead') and r['other']=='full')):
            print(*list(r.values())[:5],*[round(y,6)for y in [r['gain'],lo,hi]])
    write('paired',data)
if __name__=='__main__':main()
