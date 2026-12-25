"""Measurement physics, using disjoint target trajectories. Only run full() after decisions."""
from collect import *
import sys,hashlib
def run(theta):
    m=model(0)
    drag=np.zeros((T,4));drag[:,0]=-.0063*ramp(96,38)
    drag[:,1]=-.0026*ramp(27)-.0019*ramp(26,52)+.0014*ramp(24,108)
    pulse=np.zeros_like(drag)
    pulse[:,1]=-.0036*(ramp(19)-ramp(15,38))-.0052*(ramp(18,73)-ramp(30,115))
    def one(x):
        a=rollout(m,drag,x)
        b=rollout(m,pulse,x)
        return [np.abs(a[38:,0]).sum()*.001,-1000*b[73:130,3].min()]
    return np.array([one(x)for x in theta])
def check(path):
    for r in Path(path).read_text().splitlines():
        h,f=r.split();assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
def demo():
    check('results/calibration.sha256')
    old=np.load('../08a_sensory/data/held.npz')['meta'][:64,1:]
    labels=run(old);assert np.all(labels.std(0)>1.e-5)
    np.save('data/demo.npy',labels)
    print('demo',labels.shape,labels.std(0))
def full():
    check('results/locked.sha256')
    params=np.load('data/params.npy')[5120:].reshape(-1,4)
    scores=run(params).reshape(2048,2,2)
    assert np.isfinite(scores).all()
    np.save('data/held.npy',scores)
    print('held task outcomes',scores.shape)
if __name__=='__main__':
    if sys.argv[1]=='demos':demo()
    elif sys.argv[1]=='held':full()
    else:raise ValueError('phase')
