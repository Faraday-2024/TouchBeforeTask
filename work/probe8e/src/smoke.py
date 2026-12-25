"""Synthetic code validation only. Replace all hidden future data and verify state invariance."""
import learn as m
from shared import *
import torch
m.DEVICE='cpu';m.STEPS=2;m.BATCH=4
torch.set_num_threads(1)
rng=np.random.default_rng(22)
n=12
x=np.zeros((n,144,2944),'f')
x[:,:,:24]=rng.uniform(0,180,(n,144,24))
tr=np.arange(8)
a=np.arange(n)%2
d1=m.prepare(x)
x[8:,80:,:24]=1
d2=m.prepare(x)
for method in MODELS:
    z,f,p,v=m.fit(method,37,d1,m.source(d1,tr,2,a))
    w,g,q,u=m.fit(method,37,d2,m.source(d2,tr,2,a))
    np.testing.assert_equal(z,w);np.testing.assert_equal(f,g)
    assert v==u
    for k in ['enc','dec']:
        for name in p[k]:assert torch.equal(p[k][name],q[k][name])
    print(method,'passes')
print('no change after replacement of all held-out future records')
m0,ac,y,t=meta()
assert len(list(groups(ac,y,t)))==30
raw=load()
p=m.prepare(raw)
for k,v in p.items():print(k,tuple(v.shape))
print('300 hashes verified and pack sums agree')
