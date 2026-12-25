"""Use the 04 contact bench's XML. All target actions start from reset, no privileged state in x/y."""
import numpy as np, mujoco as mj,os,time
from pathlib import Path
from legacy import XML
T=160
t=np.arange(T)+1
def ramp(n,offset=0):
    u=np.clip((t-offset)/n,0.,1.)
    return u*u*(3.-2*u)
def controls():
    # planar commands (x,z), applied loads (Fx,Fz)
    c=np.zeros((7,T,4))
    c[0,:,1]=-.0036*ramp(40)
    c[0,:,0]=.0034*ramp(75,60)
    c[1,:,3]=-2.5*ramp(40)
    c[1,:,0]=.0045*ramp(94,55)
    c[2,:,1]=-.0055*ramp(108)
    c[3,:,1]=-.0028*ramp(14,16)
    c[4,:,3]=-3.*ramp(36)
    c[4,:,2]=2.90*ramp(27,133)
    c[5,:,3]=-2.1*ramp(70)
    c[6,:,1]=-.0042*(ramp(25)-.85*ramp(9,90))
    return c
def model(i):
    m=mj.MjModel.from_xml_string(XML)
    if i in (1,4,5):
        start=0 if i==4 else 1
        m.actuator_gainprm[start:]=0;m.actuator_biasprm[start:]=0
    return m,mj.MjData(m)
def rollout(pair,c,theta):
    m,d=pair
    mu,k,b,s=theta
    m.geom_friction[0,0]=mu;m.jnt_stiffness[0]=k;m.dof_damping[0]=b
    m.geom_solref[:,0]=s
    mj.mj_resetData(m,d)
    v=np.empty((T,4))
    for i,u in enumerate(c):
        d.ctrl[:]=u[:2];d.qfrc_applied[1:]=u[2:]
        mj.mj_step(m,d)
        v[i,:2]=d.actuator_force;v[i,2:]=d.qpos[1:]
    assert not d.warning.number.any() and np.isfinite(v).all()
    return v
def main():
    print('mujoco',mj.__version__,'numpy',np.__version__,flush=True)
    sizes=[2560,512,640,640]
    n=sum(sizes);X=np.empty((n,T,6),'f');Y=np.empty((n,3,T,4),'f')
    U=np.empty((n,3));W=np.empty((n,3));meta=np.empty((n,5))
    ctr=controls();machine=[model(i) for i in range(7)]
    start=time.time();j=0
    for split,count in enumerate(sizes):
        rng=np.random.default_rng(82001+split)
        for i in range(count):
            theta=rng.uniform([.20,450,3,.003],[.96,1800,19,.009])
            if split==3:
                theta[0]=rng.uniform(.10,.19) if rng.random()<.5 else rng.uniform(.97,1.18)
                theta[1]=rng.uniform(260,440) if rng.random()<.5 else rng.uniform(1820,2300)
            meta[j]=[split,*theta]
            c=ctr.copy()
            c[0,:,0]*=rng.uniform(.84,1.16);c[0,:,1]*=rng.uniform(.84,1.16)
            c[0,:,0]+=rng.uniform(-.00020,.00020)*np.sin(rng.uniform(.06,.22)*t)*ramp(50,44)
            v=np.stack([rollout(pair,u,theta) for pair,u in zip(machine,c)])
            # One noisy robot-side probe. No object state, contact flags, material values, ID or cost.
            X[j,:,:4]=v[0]+rng.normal(size=(T,4))*[.032,.040,1.6e-5,1.6e-5]
            X[j,:,4:]=c[0,:,:2]
            Y[j]=v[1:4]+rng.normal(size=(3,T,4))*[.032,.040,1.6e-5,1.6e-5]
            # Training action outcome scores are observable functions of the recorded noisy signals.
            U[j]=[Y[j,0,83:131,0].mean(),-Y[j,1,124:,1].mean(),(-Y[j,2,:64,1]).max()]
            # New actions: tangential slip under disturbance, load compression, rebound travel after unloading.
            W[j]=[abs(v[4,-1,2])*1e3,-v[5,-10:,3].mean()*1e3,np.ptp(v[6,99:135,3])*1e3]
            j+=1
            if j%512==0:print('objects',j,'sec',round(time.time()-start,1),flush=True)
    assert np.unique(meta[:,1:],axis=0).shape[0]==n
    print('train targets',U.min(0),U.max(0),'held response ranges',W.min(0),W.max(0))
    # Training file and post-freeze evaluation file are separate.
    np.savez('data/experience.npz',x=X,y=Y[:2560],u=U[:2560].astype('f'))
    np.savez('data/held.npz',w=W,meta=meta)
    print('OK',X.shape,Y.shape,flush=True)
if __name__=='__main__':main()
