"""Identical pre-decision records, different subsequent sensor relations only."""
from loop9 import *
def generate():
    assert not Path('results/paired_worlds.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    for i,seed in enumerate(RECOVERY):
        w,views=make_world(te,lib,scale,seed,both('perm'),64)
        h,records=explore(tab,w.obs[...,0],w.read,w.feedback,['random'],None,seed)
        at,j,k,_,x,*_=records
        onset=np.concatenate([v[3][0] for v in views])
        active=(at>=onset[j]+64)&(at+H<=T)&(k==j//64)&(x[:,4]>=np.log1p(64)-1e-12)
        ix=np.flatnonzero(active)
        q=ix[np.unique(j[ix],return_index=True)[1]]
        n=len(q)
        rec=[v[q] for v in records]
        changes=np.random.default_rng(seed+917).integers(1,65,128)[j[q]]
        for case in CATS:
            restores={'stay':np.full(n,H),'instant':np.zeros(n,int),'jitter':changes,'relapse':changes}
            start=restores[case]
            stop=start+32 if case=='relapse' else np.full(n,H)
            d=branches(tab,w,h[:,0],rec,start,stop)
            if case=='stay':first=d['first_positive'].copy()
            if case!='instant':np.testing.assert_array_equal(first,d['first_positive'])
            for u,obj in enumerate(rec[1]):
                rows.append(dict(case=case,rep=int(i*128+obj),restore=int(start[u]),expiry=int(stop[u]),
                    **{f:float(v[u]) if v.dtype.kind=='f' else int(v[u]) for f,v in d.items()}))
        print(stamp(),seed,n,'of 128 prefixes in four paired worlds',flush=True)
    save('paired_worlds',rows)
    print(stamp(),len(rows),'worlds',flush=True)
if __name__=='__main__':execute('recovery9',generate)

