"""Small synthetic unit test on CPU. No public measurements used."""
from learn import *
torch.set_num_threads(1)
rng=np.random.default_rng(8146)
v=rng.standard_normal((24,4096,3),dtype='f')
w=rng.standard_normal((16,4096,3),dtype='f')
a=prepare(v,w,'cpu')
v[16:]=rng.standard_normal(v[16:].shape,dtype='f')*12.
b=prepare(v,w,'cpu')
for mode in MODES:
    z,state,loss=train(a,mode,11,steps=2)
    altered,state2,loss2=train(b,mode,11,steps=2)
    assert loss==loss2 and np.array_equal(z[:16],altered[:16])
    assert not np.array_equal(z[16:],altered[16:])
    assert all(torch.equal(t,state2[k])for k,t in state.items())
    print(mode,'PASS')
print('PASS synthetic writer independence on 10 methods')
