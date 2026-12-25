"""Matching uses standardized distances only. No evaluation data before all index files are locked."""
from evaluate import np,features,standard,N,Path,hashlib
def streams():
    with np.load('results/vectors.npz')as f:
        assert len(f.files)==42
        for k in f.files:yield k,standard(f[k].astype(float))
    old=np.load('../08a_sensory/data/experience.npz')['x'][:N]
    new=np.load('data/probes.npy').reshape(-1,160,6)
    for k,z in features(np.concatenate([old,new])).items():yield k+'_0',standard(z.astype(float))
def split(z):
    return z[:N],z[N:].reshape(1536,2,4,-1)
def distance(a,b):
    return ((a-b)**2).sum(-1)
def identity(g):
    A,Q,M,P=np.moveaxis(g,2,0)
    qa=distance(Q,A);qaw=distance(Q,A[:,::-1])
    corr=lambda good,bad:.5+.5*np.sign(bad-good)
    trap=corr(qa,distance(Q,M[:,::-1]))
    fair=corr(qa,qaw)
    null=corr(distance(P,A),distance(P,A[:,::-1]))
    swap=corr(qa.sum(1),qaw.sum(1))
    return np.stack([trap,fair,null,np.tile(swap[:,None],(1,2))],axis=-1)
def archive(old,g):
    q=g[:,:,[1,3],:].reshape(-1,g.shape[-1])
    n2=(old*old).sum(-1)
    out=np.concatenate([(n2-2*rows@old.T).argmin(1)for rows in np.array_split(q,12)])
    return out.reshape(1536,2,2).astype('int16')
def main():
    trials={};near={}
    for k,z in streams():
        tr,q=split(z)
        assert np.isfinite(z).all()
        trials[k]=identity(q).astype('f')
        near[k]=archive(tr,q) if k!='blank_0' else np.full((1536,2,2),-1,'int16')
    assert len(trials)==47
    assert (trials['commands_0'][:,:,0]==0).all() and (trials['blank_0']==.5).all()
    assert (trials['commands_0'][:,:,1:]==.5).all()
    np.savez_compressed('results/choice.npz',**trials)
    np.savez_compressed('results/near.npz',**near)
    print('decisions locked for',len(trials),'methods and seeds. No outcomes used.')
if __name__=='__main__':main()
