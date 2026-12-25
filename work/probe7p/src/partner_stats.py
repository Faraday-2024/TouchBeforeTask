from util import *
keys="loss task fee early late used falseUse alarm found wrong solved tail confidence deadProb possible located first last batches".split()
def collect():
    bags=pack(read('partner'),['world','policy'],keys,384)
    plans=sorted({p for _,p in bags})
    for (w,p),a in bags.items():
        col=lambda s:a[:,keys.index(s)]
        np.testing.assert_allclose(col("task")+col("fee"),col("loss"),rtol=0,atol=1e-12)
        np.testing.assert_allclose(col("early")*.01+col("late")*.01,col("fee"),rtol=0,atol=1e-12)
        assert np.all(col("early")>=col("late"))
        if p=='onlyOne':assert np.array_equal(col("loss"),bags[w,'blind'][:,0])
        if w=='spoof':
            for key in ['early','late','used','confidence','deadProb','first','last','batches']:
                assert np.array_equal(col(key),bags['recover',p][:,keys.index(key)])
    for p in plans:bags['mix',p]=.25*bags['dead',p]+.75*bags['recover',p]
    return bags,plans
if __name__=='__main__':
    x,p=collect()
    groups=['mix','dead','recover','start','delay','brief','swap','spoof']
    best=min(read('partner_validation'),key=lambda r:float(r['loss']))['policy']
    out=contrast('partner',x,keys,groups,p,[('batch',j)for j in p if j!='batch'],1839101,['loss','task','fee','solved','alarm','tail','late'])
    print('strongest',best)
    summarize(x,['mix'],p,keys,'loss task fee early late alarm solved deadProb first last batches'.split())
    summarize(x,groups[1:],['batch',best,'noDead','blind'],keys,'loss task fee alarm solved falseUse deadProb first last'.split())
    view(out,['mix','dead','recover','delay'],['loss'])
    for w in groups[1:]:
        v=x[w,'batch']
        print(w, {k:round(v[:,keys.index(k)].sum()) for k in ('alarm','possible','solved','located','wrong')},'last probe by 20',int((v[:,keys.index('last')]<=20).sum()))
