"""Separate fixed probe and three independent outcome rollouts. SI units unless labelled."""
import argparse
import csv
from pathlib import Path
import numpy as np
import mujoco as mj

XML = """
<mujoco>
 <option timestep="0.001" gravity="0 0 0" integrator="implicitfast" cone="elliptic" impratio="100" tolerance="1e-10"/>
 <default>
  <geom condim="3" solref="0.006 1" solimp="0.85 0.92 0.001"/>
 </default>
 <worldbody>
  <body name="pad" pos="0 0 -0.02">
   <joint type="slide" axis="0 0 1" name="spring" stiffness="1000" damping="10"/>
   <geom type="box" name="surface" size=".25 .04 .02" mass="0.05" friction="0.5"/>
  </body>
  <body name="tip" pos="0 0 .01">
   <joint type="slide" axis="1 0 0" name="x"/>
   <joint type="slide" axis="0 0 1" name="z"/>
   <geom type="sphere" size=".01" mass="0.08" friction="0.01"/>
  </body>
 </worldbody>
 <actuator>
  <position joint="x" kp="2500" kv="18"/>
  <position joint="z" kp="6000" kv="32"/>
 </actuator>
</mujoco>
"""
def ramp(n):
    t = np.arange(1,n+1)/n
    return (3-2*t)*t*t

def controls(mode):
    # Per millisecond sample: lateral and vertical position command, external x,z loads.
    u = np.zeros((300,4))
    if mode == 'probe':
        u[:,1] = -.004*np.r_[ramp(80),np.ones(220)]
        u[150:275,0] = np.arange(1,126)*.00002
        u[275:,0] = .0025
    if mode in ('slip','drag'):
        u[:,3] = -3*np.r_[ramp(55),np.ones(245)]
        if mode == 'slip':
            u[280:,2] = np.linspace(0,3.3,20)
        else:
            u[150:,0] = np.arange(1,151)*.00002
    if mode == 'press':
        u[:,1] = -.006*np.r_[ramp(140),np.ones(160)]
    return u

class Bench:
    def __init__(self, substeps=1):
        self.substeps = substeps
        self.setups = []
        for mode in ('probe','slip','drag','press'):
            m = mj.MjModel.from_xml_string(XML)
            m.opt.timestep = .001/substeps
            if mode in ('slip','drag'):
                # Disable the z servo for a force-controlled normal load.
                start = 0 if mode=='slip' else 1
                m.actuator_gainprm[start:] = 0
                m.actuator_biasprm[start:] = 0
            self.setups.append((m,mj.MjData(m),controls(mode)))

    def run(self, mu, k):
        out = np.empty((4,300,5))
        for a,(m,d,u) in enumerate(self.setups):
            m.geom_friction[0,0] = mu
            m.jnt_stiffness[0] = k
            mj.mj_resetData(m,d)
            for t,v in enumerate(u):
                d.ctrl[:] = v[:2]
                d.qfrc_applied[1:] = v[2:]
                mj.mj_step(m,d,nstep=self.substeps)
                out[a,t,:2] = d.actuator_force
                out[a,t,2:4] = d.qpos[1:]
                out[a,t,4] = d.ncon
            assert not np.any(d.warning.number)
        assert np.isfinite(out).all()
        if not np.all(out[:,100:,4] >= 1):
            raise RuntimeError(('contact lost',mu,k,out[:,100:,4].mean(1)))
        p,s,d,z = out
        # Robot-side effort only, no access to simulator contact forces or pad displacement.
        read = [-p[115:145,1].mean(), p[210:265,0].mean(), -p[210:265,1].mean()]
        truth = [s[-1,2]*1000, d[220:290,0].mean(), (-z[:,1]).max()]
        return np.r_[read,truth],p[:,:4].copy()

def generate(path,n,substeps=1):
    bench = Bench(substeps)
    data, histories = [], []
    for split in range(2):
        for i in range(n):
            for j in range(n):
                mu = .2+.76*(2*i+split+.5)/(2*n)
                k = 450+1350*(2*j+split+.5)/(2*n)
                val,hist = bench.run(mu,k)
                data.append([split,i,j,mu,k,*val])
                histories.append(hist)
        print('finished grid',split,n,n)
    path.mkdir(exist_ok=True,parents=True)
    fields = 'test i j mu k_N_m press_probe_N shear_probe_N normal_probe_N slip_mm drag_N peak_N'.split()
    with (path/'physics.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(data)
    np.save(path/'probe_history.npy',np.asarray(histories,dtype=np.float32))
    x = np.asarray(data)
    print('ranges',x[:,5:].min(0),x[:,5:].max(0))
    print('first, soft-grippy, hard-grippy',x[[0,n*(n-1),n*n-1],5:])
    for v in x[:,8:].T:
        r = v.reshape(2,n,n)
        print('mean effects of mu / k, as fractions of variance',
              (r.mean(2).var(1)/r.var((1,2))).round(6),(r.mean(1).var(1)/r.var((1,2))).round(6))
    return x

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--n',type=int,default=20)
    parser.add_argument('--substeps',type=int,default=1)
    args=parser.parse_args()
    print('mujoco',mj.__version__,'numpy',np.__version__)
    generate(args.path,args.n,args.substeps)
