"""Measurements only after the frozen matching decisions have been hashed."""
from collect import controls,rollout,ramp,model,T,np,Path
import hashlib
def main():
    for f in ('results/choices.sha256','results/probes.sha256'):
        for line in Path(f).read_text().splitlines():
            digest,name=line.split()
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    keys=np.load('data/keys.npz')
    pars=keys['theta'].reshape(-1,4)
    src=np.load('../08a_sensory/data/held.npz')
    bank=src['meta'][:2560,1:]
    c=controls();m=[model(j)for j in range(7)]
    path=np.zeros((T,4));path[:,1]=-.0043*ramp(35)
    path[:,0]=.0046*(ramp(41,40)-ramp(55,94))
    def cycle(theta):
        x=rollout(m[0],path,theta)
        dx=np.diff(x[:,2],prepend=0.)
        return 1000*np.maximum(x[:,0]*dx,0).sum()
    def prior(theta):
        v,b,d=[rollout(m[j],c[j],theta)for j in (4,5,6)]
        return [abs(v[-1,2])*1e3,-b[-10:,3].mean()*1e3,np.ptp(d[99:135,3])*1e3]
    assert np.allclose([prior(t)for t in bank[::32]],src['w'][:2560:32],atol=1.e-10,rtol=0.)
    w=np.column_stack([src['w'][:2560],[cycle(x)for x in bank]])
    y=np.array([prior(t)+[cycle(t)]for t in pars]).reshape(1536,2,4)
    assert np.isfinite(y).all() and (w.std(0)>0).all()
    print('old',w.shape,'counterfactual pairs',y.shape,'range',y.min((0,1)),y.max((0,1)))
    print('max clean vertical-signal change for friction-only intervention',keys['clean_delta'][:768,2].max(0))
    print('max clean vertical-signal change for stiffness-only intervention',keys['clean_delta'][768:,2].max(0))
    np.savez('data/outcomes.npz',bank=w,paired=y,commands=path)
if __name__=='__main__':main()
