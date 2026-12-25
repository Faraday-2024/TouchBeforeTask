"""Paired trajectories only. There are no evaluation targets in the sensor files."""
from collect import *
L,V,B=4096,1024,2048
S=L+V
NPAIR=S+B
def main():
    rng=np.random.default_rng(893107)
    m=model(0)
    std=controls()[0]
    low=np.array([.2,450,3,.003]);high=np.array([.96,1800,19,.009])
    X=np.empty((NPAIR,2,4,T,6),'f')
    theta=np.empty((NPAIR,2,4))
    def action():
        u=std.copy()
        u[:,0]*=1.4*rng.random()**1.30;u[:,1]*=rng.uniform(.65,1.35)
        u[:,0]+=rng.uniform(-.00020,.00020)*np.sin(rng.uniform(.06,.22)*t)*ramp(50,44)
        return u
    sigma=[.032,.04,1.6e-5,1.6e-5]
    print('MuJoCo',mj.__version__,'NumPy',np.__version__)
    for i in range(NPAIR):
        z=rng.random((2,4))
        if rng.random()<.5:
            r=np.exp(rng.uniform(np.log(.02),np.log(.40)))
            z[1]=1-abs(1-((z[0]+r*rng.normal(size=4))%2))
        theta[i]=low+z*(high-low)
        cmd=[action(),action()]
        for j in (0,1):
            val=[rollout(m,c,theta[i,j])for c in [cmd[j],cmd[1-j],std]]
            for k,u in enumerate([cmd[j],cmd[j],cmd[1-j],std]):
                X[i,j,k,:,:4]=val[[0,0,1,2][k]]+sigma*rng.normal(size=(T,4))
                X[i,j,k,:,4:]=u[:,:2]
        if (i+1)%1024==0:print('pairs',i+1)
    a=Path('../08a_sensory/data');b=Path('../08b_pairs')
    old=[np.load(a/'held.npz')['meta'][:,1:],np.load(a/'new_held.npz')['meta']]
    old+=[np.load(b/d/'keys.npz')['theta'].reshape(-1,4)for d in ['data','narrow']]
    allp=np.vstack(old+[theta.reshape(-1,4)])
    assert len(np.unique(allp,axis=0))==len(allp)==25600
    assert np.all(theta[:,0]!=theta[:,1])
    assert np.array_equal(X[:,:,0,:,4:],X[:,:,1,:,4:]) and np.array_equal(X[:,:,0,:,4:],X[:,::-1,2,:,4:])
    assert np.all(X[:,:,3,:,4:]==X[0,0,3,:,4:])
    assert (np.any(X[:,:,0,:,:4]!=X[:,:,1,:,:4],axis=(2,3))).all()
    np.save('data/first.npy',X[:,:,0])
    np.save('data/training.npy',X[:S,:,1:])
    np.save('data/paid.npy',X[S:,:,1:])
    np.save('data/params.npy',theta)
    print('unique',len(allp),'new trajectories',X.shape)
if __name__=='__main__':main()
