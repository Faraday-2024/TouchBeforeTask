"""Post-hoc conditional permutation controls preserving the removal budget."""
from twins import np,write,csv,OUT
def main():
    rows=list(csv.DictReader((OUT/'reconsider.csv').open(encoding='utf8')))
    cases=['P','R','L','J']
    parts=[[r for r in rows if r['world']==c] for c in cases]
    assert len({tuple(r['rep'] for r in part) for part in parts})==1
    n=len(parts[0])
    def col(name):return np.array([[float(r[name]) for r in group] for group in parts])
    assert (col('time')>=33).all()
    rng=np.random.default_rng(903743)
    w=np.empty((20001,n))
    w[0]=1/n
    for start in range(1,len(w),250):
        j=rng.integers(0,n,(250,n))
        w[start:start+250]=np.bincount((j+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)/n
    def avg(a):return w@a.mean(0)
    p=col('first').astype(bool)
    q=col('second').astype(bool)
    channel=col('channel').astype(int)
    gain=col('keep')-col('erase')
    rule=~p&q
    take=avg(rule*gain)
    results=[]
    def append(k,vals,removed):
        lo,hi=np.quantile(vals[1:],[.025,.975])
        results.append(dict(metric=k,n=n,paths=n*4,subset_or_quota=int(removed),mean=vals[0],lo=lo,hi=hi))
    for name,strata in [('channel',channel),('preserve_first',2*channel+p),('preserve_second',2*channel+q)]:
        shuffled=np.zeros(len(w))
        for k in np.unique(strata):
            mask=strata==k
            fraction=avg(mask&rule)/np.maximum(1e-12,avg(mask))
            shuffled+=fraction*avg(mask*gain)
        append(name,take-shuffled,rule.sum())
    for a,b in [(0,0),(0,1),(1,0),(1,1)]:
        subset=(p==a)&(q==b)
        den=avg(subset)
        assert (den>0).all()
        append('keep_minus_erase_%d%d'%(a,b),avg(gain*subset)/den,subset.sum())
    write('conditional',results)
    print('Conditional reassignment for',n,'histories, maintaining the removal quota',rule.sum())
if __name__=='__main__':main()
