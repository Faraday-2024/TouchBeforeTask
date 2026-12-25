from common import *
a,b=map(pmf,calib())
def fit():
    table=np.array([float(r['support'])for r in read('emcheck')]).reshape(37,13)
    v=np.full(13,1./13)
    L=[]
    for k in range(1,37):
        t=9 if k<=12 else (k*5)%12
        y=(7*k+2)%9
        row=np.where(np.arange(13)<=t,a[y],b[y])
        if k>12:
            yp=(y+1)%9
            row*=np.where(np.arange(13)<=(t+1)%12,a[yp],b[yp])
        L.append(row)
        for _ in range(4):
            raw=np.array(L)*v
            v=(np.sum(raw/raw.sum(1)[:,None],0)+2./13)/(len(L)+2)
        np.testing.assert_allclose(v,table[k],rtol=0,atol=2.e-14)
    return table
def dp(v,l):
    g=np.linspace(0,1,l+1);x=np.zeros(l+1)
    q=a[:,None]*g+b[:,None]*(1-g)
    after=a[:,None]*g/q
    policy=[]
    for t in reversed(range(12)):
        if t==11:later=x
        else:later=np.interp(g+(1-g)*v[t+1]/v[t+1:].sum(),g,x)
        no=later+32*np.minimum(.08*g,.24*(1-g))
        pay=1.28+(q*np.interp(after,g,no)).sum(0)
        policy.append(pay<no-1e-12)
        x=np.minimum(no,pay)
    return np.array(policy[::-1]),np.interp(v[0],g,x)
def moments(k):
    # Sum weights by matrix multiplication. To compute products insert
    # diagonal state factors in the partition function at selected times.
    g=np.arange(25)/24
    def integrand(r):return math.prod((i-1+2/13)/i for i in range(1,r+1))if r>=0 else 0.
    transfer=np.array([[integrand(j-i)for j in range(25)] for i in range(25)])
    maps=[transfer.copy()for _ in range(13)]
    for n in range(1,k+1):
        t=9 if n<=12 else n*5%12;y=(7*n+2)%9
        maps[t]*=a[y]*g+b[y]*(1-g)
    def z(*args):
        x=np.eye(25)[0]
        for j,u in enumerate(maps):
            x=x@u
            for s in args:
                if s==j:x*=g
        return x[-1]
    w=z()
    f=np.array([z(t)for t in range(12)])/w
    bivar=np.array([[z(s,t)for t in range(12)]for s in range(12)])/w
    if k==0:np.testing.assert_allclose(f,np.arange(1,13)/13,atol=1e-14)
    def loss(x):return np.minimum(.08*x,.24*(1-x))
    result=[]
    for t in range(12):
        py=f[t]*a+(1-f[t])*b
        pred=np.array([(f*b[y]+(a[y]-b[y])*bivar[t])/py[y]for y in range(9)])
        same=np.array([(f[t:]*b[y]+(a[y]-b[y])*f[t])/py[y]for y in range(9)])
        v0=loss(f[t:]).sum()-py@loss(same).sum(1)
        v1=loss(f).sum()-py@loss(pred).sum(1)
        err=py@((pred-f)**2).sum(1)
        for s in range(12):result.append([f[t],bivar[t,s],v0,v1,err])
    return np.array(result)
tab=fit()
print('36 EM fits with mixed patterns verified')
out=[]
for k in (0,12,24,36):
    rows=[r for r in read('dpcheck')if int(r['history'])==k]
    policy,value=dp(tab[k],200)
    expect=np.array([int(r['check'])for r in rows]).reshape(12,201)
    assert np.array_equal(policy,expect)
    assert abs(value-float(rows[0]['value']))<1.e-11
    fine,exact=dp(tab[k],4000)
    A=np.array([[float(r[t])for t in ('mu','product','now','later','var')] for r in read('latcheck')if int(r['history'])==k])
    B=moments(k)
    delta=abs(A-B).max()
    assert delta<1.e-12
    out.append(dict(k=k,grid=policy.size,coarse_gaps=int((policy!=fine[:,::20]).sum()),value=value,fine=exact,lattice_max=delta))
    print(out[-1])
write('checked',out)

