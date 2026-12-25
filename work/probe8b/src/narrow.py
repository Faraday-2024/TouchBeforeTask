"""First stage. Only candidate probes. No action scores."""
from pathlib import Path
import numpy as np,sys
sys.path.insert(0,str(Path('src').resolve()))
from collect import controls,rollout,model,t,T,ramp,mj
BASE=Path('../08a_sensory')
P=768
def generate():
    rng=np.random.default_rng(882127)
    print(mj.__version__,np.__version__)
    m=model(0)
    def command(ood):
        u=controls()[0]
        for j in (0,1):
            if ood:
                a=rng.uniform(.63,.8) if rng.random()<.5 else rng.uniform(1.20,1.38)
            else:a=rng.uniform(.84,1.16)
            u[:,j]*=a
        u[:,0]+=rng.uniform(-.00020,.00020)*np.sin(rng.uniform(.06,.22)*t)*ramp(50,44)
        return u
    low=np.array([.2,450.,3.,.003]);high=np.array([.96,1800.,19.,.009])
    params=np.empty((2*P,2,4));X=np.empty((2*P,2,4,T,6),'f')
    diff=np.empty((2*P,2,4))
    for i in range(2*P):
        which=i//P
        params[i]=rng.uniform(low,high)
        while True:
            proposal=rng.uniform(low[which],high[which],2)
            if 0.<abs(proposal[0]-proposal[1])<.1*(high[which]-low[which]):break
        params[i,:,which]=proposal
        A=command(False);Q=command(True)
        signals=[]
        for side,theta in enumerate(params[i]):
            moves=[A,Q,command(False),command(True)]
            v=np.stack([rollout(m,c,theta) for c in moves])
            signals.append(v[:2])
            for j,u in enumerate(moves):
                noisy=v[j]+rng.normal(size=(T,4))*[.032,.04,1.6e-5,1.6e-5]
                X[i,side,j]=np.column_stack((noisy,u[:,:2]))
        diff[i]=np.max(abs(signals[0]-signals[1]),axis=1)
        if (i+1)%256==0:print('finished pairs',i+1)
    old=np.concatenate([np.load(BASE/'data/held.npz')['meta'][:,1:],np.load(BASE/'data/new_held.npz')['meta']])
    combined=np.concatenate([old,np.load('data/keys.npz')['theta'].reshape(-1,4),params.reshape(-1,4)])
    assert len(combined)==len(np.unique(combined,axis=0))
    assert (X[:,0,:2,:,4:]==X[:,1,:2,:,4:]).all()
    assert np.all(np.any(X[:,0,2:,:,4:]!=X[:,1,2:,:,4:],axis=(-1,-2)))
    assert np.all(np.any(X[:,:,1,:,:4]!=X[:,:,2,:,:4],axis=(-1,-2)))
    assert (np.count_nonzero(params[:,0]!=params[:,1],axis=1)==1).all()
    assert (params[:P,0,0]!=params[:P,1,0]).all() and (params[P:,0,1]!=params[P:,1,1]).all()
    np.save('narrow/probes.npy',X)
    np.savez('narrow/keys.npz',theta=params,clean_delta=diff)
    print('saved',X.shape,len(combined),'unique parameter sets including both previous cohorts')
if __name__=='__main__':generate()
