"""Old calibration, constants, record keeping and analytic indistinguishability checks."""
import os,sys,csv,io,hashlib,math,time
from datetime import datetime
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
def rows(name):
    with Path('results',name+'.csv').open(encoding='utf-8') as f:return list(csv.DictReader(f))
def log(*args):print(datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def table(name,data,verify):
    path=Path('results',name+'.csv')
    s=io.StringIO(newline='')
    wr=csv.DictWriter(s,fieldnames=list(data[0]))
    wr.writeheader();wr.writerows(data)
    v=s.getvalue().encode('utf8')
    if verify:
        assert path.read_bytes()==v,name
        log('matched',name,len(data))
    else:
        with path.open('xb') as f:f.write(v)
        log('saved',name,len(data))
def once(name,fn):
    lock=Path('results',name+'.lock')
    lock.touch(exist_ok=False)
    try:fn('--verify' in sys.argv)
    finally:lock.unlink()
def calibration():
    assert hashlib.sha256(Path('results/calibration.csv').read_bytes()).hexdigest()=='cb30e161b71e3cb129817fc73beec93cee02f2d8dbb3098a7a9ca8d70b5c0953'
    mat=np.asarray([[[float(r[s+str(i)]) for i in range(8)] for s in ('ok','bad')] for r in rows('calibration')])
    np.testing.assert_allclose(mat.sum(2),1.,atol=1e-10)
    alarm=mat[:,1]>mat[:,0]
    rates=(mat*alarm[:,None]).sum(2)
    return rates.mean(0)
FP,TP=calibration()
SLOPE=TP-FP
BASE=np.array([.56,.40,.56,.40])
def flag(p):return FP+p*SLOPE
def hb(p):return -p*np.log(p)-(1-p)*np.log1p(-p)
BINS=np.array([-.32,-.16,0.,.16,.32])
PRIOR=np.array([.12,.12,.52,.12,.12])
PRICE=.08
def category(x):return (x>.08).astype(np.int8)-(x<-.08).astype(np.int8)
def validate(verify):
    diagnostic=[]
    for t,b in enumerate(BASE[:2]):
        for step in [.08,.16,.24,.32]:
            # Joint masses shown for hidden state bad/good among visible cases, then apply the same stochastic readout.
            vb=.5*(b-step)/b;vg=.5*(1-b+step)/(1-b)
            assert 0<=vb<=1 and 0<=vg<=1
            contact=np.array([b-step,1-b+step])*.5
            selection=np.array([b*vb,(1-b)*vg])
            assert np.allclose(selection,contact,atol=1e-15)
            kernel=np.array([[TP,1-TP],[FP,1-FP]])
            assert np.allclose(contact@kernel,selection@kernel,atol=1e-15)
            assert abs(selection.sum()-.5)<1e-15
            diagnostic.append(dict(time=t,base=b,delta=step,visible_bad=vb,visible_good=vg,
                missing=.5,positive=(contact@kernel)[0],negative=(contact@kernel)[1],
                fixed_G=flag(b-step),fixed_R=flag(b-step),fixed_S=flag(b),
                side_G=flag(b-step),side_R=flag(b),side_S=flag(b)))
    # Full factorial table on the 16 supported patterns and each single toggle.
    x=(np.arange(16)[:,None]>>np.arange(4))%2
    same=np.repeat(x,2,axis=1)
    assert np.array_equal(same[:,::2],same[:,1::2])
    held=same.copy();held[:,1::2]=1-held[:,1::2]
    train=same[:,None,:]^np.vstack([np.eye(8,dtype=int),np.zeros((1,8),int)])[None]
    assert not (train[:,:,None,:]==held[None,None,:,:]).all(-1).any()
    log('calibration',FP,TP,'full 3-outcome laws identical, held-out combinations disjoint')
    table('alias',diagnostic,verify)
if __name__=='__main__':once('alias',validate)

