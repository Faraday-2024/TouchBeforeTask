"""Audit choices and replay 15 tables on CPU. No physical target is re-simulated here."""
from pathlib import Path
import os,sys,tempfile,shutil,math,csv,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
import numpy as np
import commit,commit2,shared,score,scores2,swaps,counter
def compare(f):
    a=list(csv.reader((root/f).open()))
    b=list(csv.reader(Path(f).open()))
    assert len(a)==len(b)
    for i,(r,s)in enumerate(zip(a,b)):
        assert len(s)==len(r)
        for v,w in zip(r,s):
            if v!=w:
                assert math.isclose(float(v),float(w),abs_tol=1e-7,rel_tol=1e-7),(f,i,v,w)
    print('verified',f,len(a)-1)
def check_inputs():
    if (root.parent/'SHA256SUMS').exists():
        for row in (root.parent/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            h,f=row.split('  ',1)
            assert hashlib.sha256((root.parent/f).read_bytes()).hexdigest()==h,f
    for path in [*Path('results').glob('*.sha256'),*Path('reuse').glob('*.sha256')]:
        shared.verify(path)
    par=np.concatenate([np.load('data/params.npy'),np.load('reuse/params.npy'),np.load('reuse/substituted.npy')])
    assert len(np.unique(par.reshape(-1,4),axis=0))==2*len(par)
    print('unique parameters incl interventions',2*len(par))
    for folder,start in [('data',5120),('reuse',0)]:
        x=np.load(folder+'/first.npy',mmap_mode='r')[start:]
        y=np.load(folder+'/paid.npy',mmap_mode='r')
        assert np.array_equal(x[:,:,:,4:],y[:,:,0,:,4:])
        assert np.array_equal(x[:,::-1,:,4:],y[:,:,1,:,4:])
        assert (y[:,:,2,:,4:]==y[0,0,2,:,4:]).all()
    for group in np.load('reuse/intervention.npy',mmap_mode='r'):
        assert np.array_equal(group[:,:,:,4:],x[:,:,:,4:])
    print('commands and hashes OK')
def decisions():
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            for d in ('data','results','reuse'):Path(d).mkdir()
            def take(files):
                for f in files:shutil.copyfile(root/f,f)
            take(['data/first.npy','data/demo.npy','reuse/first.npy','reuse/initial.npz','results/seen.npz','results/basic_seen.npz'])
            take([d+'/'+n for d in ('results','reuse') for n in ('actors.npz','calibration.npy')])
            # No paid records, evaluation labels, material keys or action tables are in this directory.
            commit.run()
            q,_=commit2.compute()
            for name,got in [('results/locked.npz',np.load('results/locked.npz')),('reuse/decisions.npz',q)]:
                saved=np.load(root/name)
                assert set(got)==set(saved.files)
                for k in saved.files:assert np.array_equal(got[k],saved[k]),k
                print('identical actions without follow-up observations',len(saved.files))
        finally:os.chdir(root)
def audit_reuse():
    # Direct primal ridge, individual paid cells only, and independent costs.
    initial=np.load('reuse/initial.npz')
    extra=np.load('reuse/continuation.npz')
    factual=np.load('reuse/branches.npz')
    demo=np.load('data/demo.npy');truth=np.load('reuse/held.npy')
    locked=np.load('reuse/decisions.npz')
    p=np.load('reuse/perturbed.npz');net=dict(np.load('reuse/actors.npz'))
    coeff=np.load('reuse/calibration.npy');cmd=commit2.signals()[0]
    swapped=np.load('reuse/intervene.npz')
    results={}
    for k in initial.files:
        x=initial[k].astype(float)
        mu=x[:2560].mean(0);sd=x[:2560].std(0)
        z=(x-mu)/sd
        c=z[:64].mean(0)
        h=z[:64]-c
        beta=np.linalg.solve(h.T@h+.64*np.eye(8),h.T@((demo-demo.mean(0))/demo.std(0)))
        init=z[2560:].reshape(2048,2,8)
        more=((extra[k].astype(float)-mu)/sd).reshape(2048,2,3,8)
        i=list(net['names']).index(k+'__full')
        model={key:v[i]for key,v in net.items()if key!='names'}
        for j,block in enumerate((init,(p[k][0]-mu)/sd,(p[k][1]-mu)/sd)):
            state,_=shared.posterior(block,cmd,beta,c)
            gain=shared.net(model,state)
            a=shared.select(gain,coeff[i,2,0],.04)
            assert np.array_equal(a,swapped[k][j]),(k,j)
        for name in locked.files:
            if not name.endswith('__'+k):continue
            method=name.split('__')[0]
            for t,task in enumerate(['sweep','pulse']):
                action=locked[name][2,:,t].astype(int)
                used=init.copy()
                n=np.zeros(2048)
                for side in [0,1]:
                    for kind in [0,1,2]:
                        ix=np.where((action==1+side+2*kind)|((action==7)&(kind==2)))[0]
                        measured=more[ix,side,kind]
                        used[ix,side]=(measured+init[ix,side])/2 if kind==0 else measured
                        n[ix]+=1
                assert np.array_equal(n,shared.count[action])
                readout=(used[:,0]-used[:,1])@beta[:,t]
                assert np.allclose(readout,factual[k][np.arange(2048),t,action],atol=1e-8)
                gap=truth[:,0,t]-truth[:,1,t]
                err=(readout*gap<0)*abs(gap)/demo[:,t].std()
                results.setdefault((task,method),[]).append((err+.04*n).mean())
    for r in csv.DictReader(open('reuse/summary.csv')):
        key=(r['task'],r['method'])
        if key in results and r['price']=='0.04':
            assert abs(np.mean(results[key])-float(r['total']))<1e-9,key
    print('replayed paid cells, direct ridge & intervention decisions',len(results))
def tables():
    with tempfile.TemporaryDirectory()as folder:
        os.chdir(folder)
        try:
            for d in ('results','data','reuse'):Path(d).mkdir()
            for n in ('results/held','results/locked','reuse/decisions','reuse/held','reuse/swapcode'):
                f=n+'.sha256'
                shutil.copyfile(root/f,f)
                for row in Path(f).read_text().splitlines():
                    _,p=row.split()
                    shutil.copyfile(root/p,p)
            shutil.copyfile(root/'data/first.npy','data/first.npy')
            score.main();counter.main();scores2.run();swaps.main()
            files=[p for d in ('results','reuse')for p in Path(d).glob('*.csv')]
            assert len(files)==15,len(files)
            for f in sorted(files):compare(f)
        finally:os.chdir(root)
if __name__=='__main__':
    os.chdir(root)
    check_inputs();decisions();audit_reuse();tables()
    print('08C VERIFIED')
