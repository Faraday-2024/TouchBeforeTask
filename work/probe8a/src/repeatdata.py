"""Only reuse the training RNG stream. No held actions, identities or split metadata needed."""
from collect import *
def varied(p,rng):
    c=p.copy()
    c[:,0]*=rng.uniform(.84,1.16);c[:,1]*=rng.uniform(.84,1.16)
    c[:,0]+=rng.uniform(-.00020,.00020)*np.sin(rng.uniform(.06,.22)*t)*ramp(50,44)
    return c
def main():
    n=2560
    source=np.load('data/experience.npz')['x'][:n]
    rng=np.random.default_rng(82001);gen=np.random.default_rng(849301)
    c=controls()[0];pair=model(0)
    targets={k:np.empty((n,3,T,4),'f')for k in ['exact','canonical','vary']}
    sigma=np.array([.032,.04,1.6e-5,1.6e-5])
    for i in range(n):
        theta=rng.uniform([.20,450,3,.003],[.96,1800,19,.009])
        probe=varied(c,rng)
        value=rollout(pair,probe,theta)
        test=np.column_stack((value+rng.normal(size=(T,4))*sigma,probe[:,:2]))
        assert np.array_equal(test.astype('f'),source[i])
        rng.normal(size=(3,T,4))
        noise=gen.normal(size=(3,T,4))*sigma
        targets['exact'][i]=value+noise
        targets['canonical'][i]=rollout(pair,c,theta)+noise
        targets['vary'][i]=np.stack([rollout(pair,varied(c,gen),theta)for j in range(3)])+noise
    print('verified training probes',n)
    np.savez('data/repeat.npz',**targets)
if __name__=='__main__':main()
