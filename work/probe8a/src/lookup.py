"""Choose one old object for each new probe. This program does not open task responses."""
from evaluate import N,features,standard
from pathlib import Path
import numpy as np,hashlib
def run():
    src=np.load('data/experience.npz')['x'][:N]
    new=np.load('data/new_x.npy')
    arrays={k+'_0':v for k,v in features(np.concatenate([src,new.reshape(-1,160,6)])).items() if k!='blank'}
    old=np.load('results/codes.npz')
    for pack in ['fresh','repeated']:
        with np.load('results/'+pack+'.npz')as f:
            for k in f.files:
                if k.endswith('_old'):continue
                train=old[k] if k in old else f[k+'_old']
                arrays[k]=np.concatenate([train[:N],f[k].reshape(-1,8)])
    chosen={}
    for k,v in arrays.items():
        A=standard(v.astype(float));X=A[:N];Q=A[N:]
        # omit the query norm, a rowwise constant
        d=(X*X).sum(1)-2*Q@X.T
        chosen[k]=d.argmin(1).reshape(-1,2).astype('int16')
    save=Path('results/lookup.npz')
    assert not save.exists() and len(chosen)==46
    np.savez(save,**chosen)
    digest=hashlib.sha256(save.read_bytes()).hexdigest()
    Path('results/lookup.sha256').write_text(digest+'  '+save.as_posix()+chr(10))
    print('queries per encoder',len(Q),'encoders',len(chosen),'sha',digest)
if __name__=='__main__':run()
