"""A prefix can be identical because even the two underlying status tapes have not separated."""
from prefix import *
def main():
    check='--verify' in sys.argv
    inputs=rows('prefix','diagnostics')
    # The uniforms for the status tapes are sampled separately from all physical records.
    lag=[]
    onset=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed+789)
        cut=rng.integers(1024,1793,SIZE)
        u=rng.random((T,SIZE))
        start=rng.integers(0,2,SIZE)
        t=np.arange(T)[:,None]
        diff=(t>=cut)&(u>=1/192)&(u<1/12)
        first=np.where(diff.any(0),diff.argmax(0),T)
        for speed in ['f','s']:
            rate=1/12 if speed=='f' else 1/192
            other=1/192 if speed=='f' else 1/12
            same=u<rate
            switch=u<np.where(t<cut,rate,other)
            same[0]=start
            switch[0]=start
            changed=np.cumsum(same,axis=0)%2!=np.cumsum(switch,axis=0)%2
            np.testing.assert_array_equal(first,np.where(changed.any(0),changed.argmax(0),T))
        lag.extend((first-cut).tolist());onset.extend(cut.tolist())
    w=weights(len(lag),1146201)
    q=[]
    for d in LEADS:
        for a in POLS:
            records=[r for r in inputs if r['lead']==str(d) and r['policy']==a]
            x=np.zeros((128,3),float)
            theory=[]
            for v in records:
                i=int(v['rep'])
                assert onset[i]==int(v['cut'])
                length=T-onset[i] if d=='end' else d
                theory.append((59/64)**length)
                same=int(float(v['identical']))
                hidden=int(lag[i]>=length)
                assert hidden<=same
                x[i]+=np.array([hidden,same-hidden,1-same])/2.
            np.testing.assert_array_equal(x.sum(1),np.ones(len(lag)))
            lo,hi=np.quantile(w@x[:,1],[.025,.975])
            q.append(dict(group=d,policy=a,n=len(records),unchanged=int(2*x[:,0].sum()),blind=int(2*x[:,1].sum()),
                separated=int(2*x[:,2].sum()),theory=np.mean(theory),frac=x[:,1].mean(),lo=lo,hi=hi))
    table('blind',q,check,'diagnostics')
if __name__=='__main__':run_once('blind',main)
