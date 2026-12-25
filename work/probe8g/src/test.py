"""Synthetic unit tests only, no model assessment."""
from network import *
from policy import *
torch.set_num_threads(1)
def main():
    rng=np.random.default_rng(399)
    v=rng.normal(size=(240,64,6))
    fut=rng.normal(size=(192,64,6))
    c=packed(v,fut,'cpu');u=v.copy();u[192:]+=100*rng.normal(size=u[192:].shape)
    b=packed(u,fut,'cpu')
    for md in METHODS:
        za,wa,la=fit(md,11,c,steps=4)
        zb,wb,lb=fit(md,11,b,steps=4)
        assert la==lb and np.array_equal(za[:192],zb[:192])
        assert all(torch.equal(wa[k][j],wb[k][j])for k in wa for j in wa[k])
    paired1,whole=permutation(192,rng)
    score=c[1]
    ys={m:target(score,m,paired1,whole)for m in METHODS}
    equal(ys['choice_shuffle'].numpy(),ys['choice'].numpy()[whole])
    equal(ys['cross'].numpy()[::2],score.numpy()[1::2])
    equal(ys['choice'].numpy()[::2],-ys['choice'].numpy()[1::2])
    for d in [8,17]:
        z=rng.normal(size=(120,2,d));y=rng.normal(size=(96,2))
        model=train_rule(z[:96],y)
        got=buy(model,z[96:,0],.05)
        z[96:,1]=rng.normal(size=z[96:,1].shape)*500
        assert np.array_equal(got[2],buy(model,z[96:,0],.05)[2])
        for j in range(24):
            x=buy(model,z[96+j:97+j,0],.05)
            for i in range(3):equal(got[i][j],x[i][0])
        z[:,1]=z[:,0]
        model=train_rule(z[:96],y)
        result=buy(model,z[96:,0],.05)
        assert not result[2].any()
        equal(result[0],reveal(model,z[96:]))
    print('PASS synthetic no held influence, matched controls, independent first probes, zero value for duplicate')
if __name__=='__main__':main()
