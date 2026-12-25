"""Duplicate the held-out command on the new objects once the lookup is frozen."""
from collect import model,rollout,np,Path
import hashlib
def run():
    sig,path=Path('narrow/choices.sha256').read_text().split()
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sig
    m=model(0)
    prior=np.load('data/outcomes.npz')
    c=prior['commands']
    def pos(theta):
        v=rollout(m,c,theta)
        return 1000*np.maximum(np.diff(v[:,2],prepend=0)*v[:,0],0.).sum()
    theta=np.load('narrow/keys.npz')['theta']
    w=np.array([pos(a)for a in theta.reshape(-1,4)]).reshape(1536,2)
    assert np.isfinite(w).all()
    print('work range',w.min(),w.max())
    np.save('narrow/work.npy',w)
if __name__=='__main__':run()
