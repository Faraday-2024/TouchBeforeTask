"""Independent arithmetic, reference support, filter equivalence, masking and explicit boundary sum."""
from stats12 import *
def ledgers():
    raw=rows('actions')
    assert len(raw)==17920
    a={(r['policy'],r['case'],r['rep']):r for r in raw}
    assert len(a)==len(raw)
    for r in raw:
        d={k:float(x) for k,x in r.items() if k not in ('policy','case')}
        assert d['review']==d['ordinary']+d['ref']==d['slide']+d['press']
        assert d['ref1']==d['r10']+d['r11'] and d['ref2']==d['r20']+d['r21']
        assert d['ordinary']==d['task0']+d['task1']
        assert d['task']+d['review']<=3072
        fee=.08*(d['task']+d['review'])/3072
        assert abs(d['fee']-fee)<1e-12
        assert abs(d['regret']+fee-d['loss'])<1e-12
        assert abs(d['regret']+fee+.04*d['ref']/3072-d['premium'])<1e-12
        assert d['report']==(d['peak']>.9) and d['mis']==(d['badpick']>0)
        pol=r['policy']
        if pol=='yoked':
            z=a['auto',r['case'],r['rep']]
            for k in ['task0','task1','r10','r11','r20','r21']:assert float(z[k])==d[k]
        if pol in ('none','pair','local'):
            assert d['ref']==0
            if pol=='none':assert d['review']==0
            if r['case'].startswith('d_'):
                assert a[pol,r['case'][2:],r['rep']]|{'case':r['case']}==r
        if pol in ('ref','first','organic','top'):assert d['review']==d['ref1']
    old=rows('actions',sub='invalid')
    assert len(old)==len(raw)
    same=0
    for r,z in zip(raw,old,strict=True):
        if r['policy'] not in ('auto','local','top','yoked'):
            assert r==z
            same+=1
    assert sum(float(r['review']) for r in raw if r['policy']=='auto')>0
    print(same,'non-value control ledgers matched before/after duration correction.')
    data=rows('fixed')
    assert len(data)==1536
    lookup={(r['case'],r['rep'],r['policy']):r for r in data}
    for r in data:
        z=lookup[r['case'],r['rep'],'task']
        assert r['task']==z['task']
        if r['policy']!='none':assert r['fee']==z['fee'] and r['review']==z['review']
    twin=rows('twins')
    assert len(twin)==768
    for r in twin:
        for d in (32,128,512):assert (int(r['delay'])>=d)==int(r['same'+str(d)])
    print('Audited every full ledger, rescheduled budget, unchanged negative controls, common schedules and prefix counts.')
def check_prequential(tab,cal,va,scale):
    n=4
    seed=1256501
    w=environment(tab,cal,va,scale,n,seed,True)
    m=w.m
    r=np.arange(m*len(ACTIVE))
    ids=r%m
    slot=slots(tab)
    matrix=reference_matrix(cal)
    val=table_values(tab,cal)
    voi0=voi(tab)
    with_refs=0
    for replay in (False,True):
        z=Memory(tab,len(ids));pair=Pair(len(ids))
        old=Filter(tab,m,['recent'])
        rng=np.random.default_rng(1256701)
        if not replay:history=[]
        # The second pass replaces *every* unseen value including unpurchased reference responses.
        for t in range(896):
            q=z.forecast()
            np.testing.assert_allclose(q[4*m:5*m],old.predict(),atol=1e-12,rtol=0)
            codes=w.mem[t,ids]
            if replay:
                a0,j0,k0,b0,x0,y0,extra0,q0=history[t]
                read=np.full_like(w.r[t,ids],98)
                h=np.flatnonzero(a0>0)
                read[h,(a0[h]>2).astype(int),(a0[h]-1)%2]=x0[h]
                h=np.flatnonzero(b0==0)
                read[h,j0[h],k0[h]]=extra0[h]
                outcome_grid=np.full_like(w.y[t,ids],np.nan)
                outcome_grid[r,j0]=y0
                def supply(t0,i,channel,rank):
                    assert (channel==k0[i]).all() and (rank==b0[i]).all()
                    return extra0[i]
                a,pick,c,x,rev,e=choice(tab,slot,q,codes,read,r)
            else:
                a,pick,c,x,rev,e=choice(tab,slot,q,codes,w.r[t],ids)
            coin=np.tile(rng.integers(0,2,n),len(CASES))
            k,b=proposals(tab,val,pair,m,t,q,c,e,coin)
            # Independent implementation of each expected-duration estimate.
            if not replay:
                j=slice(m,2*m)
                baseline=need(q[j],c[j],voi0,e[j],np.zeros(m,bool))
                np.testing.assert_array_equal(k[j],baseline)
                if t%19==0:
                    expected=np.array([[(row[k+8]/row[k+10] if row[k+10]>0 else 0.)
                        *val[k,4,int(np.rint(256*(1-row[k])))] for k in range(2)] for row in q[:m]])
                    np.testing.assert_allclose(value(q[:m],c[:m],val)[:,:,1],expected,rtol=1e-12)
            if replay:
                proxy=NS(r=read[None],y=outcome_grid[None],get=supply)
                s,p,fb,extra=outcome(proxy,0,r,a,pick,x,k,b)
                for x1,x2 in zip((a,pick,k,b,x,fb,extra,q),history[t],strict=True):np.testing.assert_array_equal(x1,x2)
            else:
                s,p,fb,extra=outcome(w,t,ids,a,pick,x,k,b)
                history.append([v.copy() for v in (a,pick,k,b,x,fb,extra,q)])
                with_refs+=int((b>0).sum())
            j=slice(4*m,5*m)
            old.update(c[j],s[j],p[j],fb[j])
            pair.observe(s,p,k)
            z.update(likelihood(tab,matrix,c,s,p,fb,k,b,extra))
    assert with_refs>0
    print('Replayed',len(history)*len(r),'masked decisions with',with_refs,'reference purchases. 07J filter matched.')
def context_check(tab,cal):
    ctx=Context(1)
    candidates=np.r_[np.full(769,4000),np.arange(1024,1793)]
    p=np.full((2,2,len(candidates)),.5)
    weights0=np.ones_like(p)/p.size
    rng=np.random.default_rng(1256801)
    mx=0.
    mat=reference_matrix(cal)
    for t in range(2160):
        if t:
            flip=np.where((candidates[None,:]<=t)^(np.arange(2)[:,None]==1),1/192,1/12)
            p=p+flip*(1.-2*p)
        k=int(rng.integers(2));b=int(rng.integers(2))
        x=int(rng.integers(8))
        z=mat[k,b,x] if rng.random()<.045 else np.ones(6)
        prob=ctx.observe(t,z[None])[0]
        numer=p*z[1:3,None,None]
        denom=numer+(1-p)*z[0]
        p=numer/denom
        weights0*=denom
        weights0/=weights0.sum()
        mx=max(mx,abs(prob-weights0[:,:,769:].sum()))
    assert mx<1e-10
    print('All 769 possible boundaries explicitly marginalized. Largest discrepancy',mx)
def main():
    ledgers()
    tab,cal,_,scale=setup()
    check_prequential(tab,cal,bank()[1],scale)
    context_check(tab,cal)
if __name__=='__main__':main()

