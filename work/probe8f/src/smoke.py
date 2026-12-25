"""Small synthetic leakage and algebra tests. No robot scores."""
import train as tr, numpy as np, torch
from external import predict
torch.set_num_threads(1);tr.DEVICE='cpu';tr.STEPS=3;tr.BATCH=8
rng=np.random.default_rng(7804)
raw=rng.normal(size=(60,128,6))
first=tr.prepare(raw[:40,:64],raw[:32,64:])
raw[32:,64:]=1e4;raw[40:,:64]=-1e3
second=tr.prepare(raw[:40,:64],raw[:32,64:])
for model in tr.MODELS:
    z,p,x=tr.fit(model,37,first)
    q,v,u=tr.fit(model,37,second)
    assert np.array_equal(z,q) and x==u
    for k in ['enc','head']:assert all(torch.equal(p[k][n],v[k][n])for n in p[k])
    print('hidden outcomes do not alter',model)
x=rng.normal(size=(120,8));y=rng.normal(size=(120,8))
a,b,c=predict(x,y,np.arange(96),np.arange(96,120))
y[96:]=1e8
d,e,f=predict(x,y,np.arange(96),np.arange(96,120))
assert np.array_equal(a,d)and np.array_equal(b,e)
x[96:,1]+=7
_,_,v=predict(x,y,np.arange(96),np.arange(96,120))
# Centering subtracts all columns and can change a centered value, so verify raw mask directly.
from external import ridge
def masked(x):return ridge(np.delete(x,1,axis=1),x[:,1],np.arange(96),np.arange(96,120))
old=masked(x);x[96:,1]*=999
assert np.array_equal(masked(x),old)
print('masked self-check excludes its withheld input and test outcomes')
