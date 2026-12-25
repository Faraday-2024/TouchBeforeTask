"""Algebraic self-tests using artificial observations only."""
from decide import *
from external import predict
rng=np.random.default_rng(991)
for d in [8,384]:
    z=rng.standard_normal((240,d))
    delta=rng.standard_normal((96,2))
    p,v,g,q,m,unit=evaluate(z,delta,0)
    z2=z.copy();z2[193::2]=rng.normal(100,5,z2[193::2].shape)
    a,b,c,*_=evaluate(z2,delta,0)
    np.testing.assert_array_equal(p,a);np.testing.assert_array_equal(g,c)
    assert np.linalg.norm(v-b)>0
    zz=np.repeat(z[::2],2,axis=0)
    first,second,score,*_=evaluate(zz,delta,0)
    np.testing.assert_allclose(first,second,atol=1e-7)
    assert np.max(abs(score))<1e-10
    print('dim',d,'held second signal cannot affect first prediction or gate, redundant signal gives zero value')
z=np.zeros((240,8))
d=np.array([[1,-1],[-1,1]]*48)
p,v,g,q,m,unit=evaluate(z,d,0)
assert not np.any(p) and not np.any(g)
assert penalty(np.array([-1.,1.]),np.zeros(2)).tolist()==[.5,.5]
s=np.arange(96);t=np.arange(96,120)
p,w,z=predict(np.ones((120,8)),np.zeros((120,8)),s,t)
assert not w.any() and not p.any()
print('ties and constant channels OK')
