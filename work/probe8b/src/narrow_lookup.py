"""Matching uses standardized distances only. No evaluation data before all index files are locked."""
from evaluate import np,features,standard,N,Path,hashlib
def streams():
    with np.load('narrow/vectors.npz')as f:
        assert len(f.files)==42
        for k in f.files:yield k,standard(f[k].astype(float))
    old=np.load('../08a_sensory/data/experience.npz')['x'][:N]
    new=np.load('narrow/probes.npy').reshape(-1,160,6)
    for k,z in features(np.concatenate([old,new])).items():yield k+'_0',standard(z.astype(float))
def split(z):
    return z[:N],z[N:].reshape(1536,2,4,-1)
def distance(a,b):
    return ((a-b)**2).sum(-1)
def compare(q,a,b):
    return .5+.5*np.sign(distance(q,b)-distance(q,a))
def pair(q,a):
    return .5+.5*np.sign(distance(q,a[:,::-1]).sum(1)-distance(q,a).sum(1))
def run():
    scores={}
    for k,z in streams():
        bank,x=split(z)
        a,q,b,r=np.moveaxis(x,2,0)
        h=(q+r)*.5
        scores[k]=np.column_stack([compare(q,a,q[:,::-1]).mean(1),
                                    compare(q,a,a[:,::-1]).mean(1),
                                    compare(q,a,b[:,::-1]).mean(1),
                                    compare(r,b,b[:,::-1]).mean(1),
                                    compare(h,b,b[:,::-1]).mean(1),
                                    pair(q,a),pair(r,b)])
    assert len(scores)==47 and np.all(scores['commands_0'][:,0]==0)
    np.savez_compressed('narrow/choice.npz',**scores)
    print('locked',len(scores),'conditions',scores['future_83'].shape)
if __name__=='__main__':run()
