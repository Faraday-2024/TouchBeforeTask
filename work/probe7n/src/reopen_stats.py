from common import *
fields='checks stopped reopen access wrong miss alarm train deploy total'.split()
keys=['world','policy']
v=pack(read('reopen'),keys,fields,256)
methods=sorted({k[1]for k in v})
for p in methods:
    for w,i,j in [('stable','early','late'),('shift','later','sooner'),('brief','briefLate','briefSoon'),('main','stable','shift')]:
        v[w,p]=.5*(v[i,p]+v[j,p])
for w in ('early','late','later','sooner','briefLate','briefSoon','constant'):
    np.testing.assert_array_equal(v[w,'freeze'][:,0],v[w,'ban'][:,0])
    assert np.all(v[w,'decay'][:,0]>=v[w,'freeze'][:,0])
    for p in methods:
        x=v[w,p]
        np.testing.assert_allclose(x[:,-1],(x[:,-2]+6*x[:,-3])/7,atol=1e-13)
s=table(v,fields,keys);write('reopen_mean',s)
out=[]
W=weights(256,1679101)
d=[]
for (w,p),x in v.items():
    if p=='decay':continue
    for j,f in enumerate(fields):
        a=v[w,'decay'][:,j]
        d.append(x[:,j]-a);out.append(dict(world=w,other=p,metric=f,value=a.mean(),base=x[:,j].mean()))
for t in range(0,len(out),40):
    q=W@np.stack(d[t:t+40]).T
    lo,hi=np.quantile(q,[.025,.975],axis=0)
    for j,row in enumerate(out[t:t+40]):row.update(gain=d[t+j].mean(),low=lo[j],high=hi[j])
write('reopen_paired',out)
for w in ('main','stable','shift','brief','constant','sooner','later'):
    print(w,'checks stopped reopen access wrong miss alarm total')
    for p in methods:
        y=v[w,p].mean(0)
        print(p,*[round(y[j],5)for j in (0,1,2,3,4,5,6,9)])
    for r in out:
        if r['world']==w and r['metric']=='total'and r['other']in ('original','floor','freeze','always'):print(r['other'],*[round(r[k],6)for k in ('gain','low','high')])
