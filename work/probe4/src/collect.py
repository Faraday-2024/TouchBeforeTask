"""Joint bank of physically simulated potential outcomes; the policy sees only purchased readings."""
from pathlib import Path
import numpy as np
import mujoco as mj
import probe

def make(slide):
    m=mj.MjModel.from_xml_string(probe.XML)
    u=np.zeros((240,3))
    if slide:
        m.actuator_gainprm[1:]=0
        m.actuator_biasprm[1:]=0
        u[:,2]=-2.2*np.r_[probe.ramp(55),np.ones(185)]
        u[120:,0]=np.arange(1,121)*.000018
    else:
        u[:,1]=-.0032*np.r_[probe.ramp(85),np.ones(155)]
    return m,mj.MjData(m),u

def touch(setup,mu,k,slide):
    m,d,u=setup
    m.geom_friction[0,0]=mu
    m.jnt_stiffness[0]=k
    mj.mj_resetData(m,d)
    x=[]
    for t,(cx,cz,fz) in enumerate(u):
        d.ctrl[0]=cx
        d.ctrl[1]=cz
        d.qfrc_applied[2]=fz
        mj.mj_step(m,d)
        if t>=100:
            assert d.ncon>=1
        if 180<=t<230:
            x.append(d.actuator_force[0] if slide else -d.actuator_force[1])
    assert not np.any(d.warning.number)
    return np.mean(x)

def generate():
    print('MuJoCo',mj.__version__,'NumPy',np.__version__)
    b=probe.Bench()
    sa,pa=make(True),make(False)
    out=[]
    for j,n in enumerate((24,24,32)):
        rng=np.random.default_rng(42500+j)
        for i,k in np.ndindex(n,n):
            mu=.2+.76*(i+rng.random())/n
            stiffness=450+1350*(k+rng.random())/n
            v,_=b.run(mu,stiffness)
            s=touch(sa,mu,stiffness,True)
            p=touch(pa,mu,stiffness,False)
            out.append([j,mu,stiffness,*v,s,p])
        print('finished',j,n*n)
    x=np.asarray(out)
    assert x.shape==(2176,11) and np.isfinite(x).all()
    for c in [1,2]:
        assert len(np.unique(x[:,c]))==len(x)
    np.savetxt('results/bank.csv',x,delimiter=',',comments='',
      header='split,mu,stiffness,first_press,first_shear,first_normal,slip_mm,drag_N,peak_N,slide_read_N,press_read_N')
    print('ranges',x[:,3:].min(0),x[:,3:].max(0))

if __name__=='__main__':
    generate()
