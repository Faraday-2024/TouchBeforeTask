"""Tiny synthetic unit check only. No robot input, no study scores."""
import train as m
import numpy as np
import torch
m.dev='cpu';m.steps=3;torch.set_num_threads(1)
r=np.random.default_rng(4)
x=r.uniform(0,200,(300,144,24)).astype('f')
y=np.repeat(list('abcde'),60)
a=np.arange(300)%2
tr=np.arange(180)
x[tr,:,0]=0
sel,ctrl,p=m.prep(x,tr,a,y)
assert len(sel)==23 and 0 not in sel
x[180:,80:]=.1
x[180:,:,0]=20
s2,c2,p2=m.prep(x,tr,a,y)
for key in m.trained:
    code,loss,par=m.fit(key,19,p)
    z,other,par2=m.fit(key,19,p2)
    assert np.array_equal(code,z) and loss==other and z.shape==(300,8)
    print(key,loss)
print('ok: held-out future and an unseen channel cannot change any written memory in this test')
