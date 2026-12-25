"""CPU audit for the 08B frozen transfer experiment. Use Python 3.11 and NumPy 1.26.4."""
from pathlib import Path
import hashlib,os,csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
root=Path(__file__).resolve().parent
os.chdir(root)
def verify():
    checks=[*Path('results').glob('*.sha256'),*Path('narrow').glob('*.sha256')]
    if Path('../SHA256SUMS').exists():checks.append(Path('../SHA256SUMS'))
    for file in checks:
        for row in file.read_text(encoding='utf8').splitlines():
            h,n=row.split('  ',1)
            p=file.parent/n if file.name=='SHA256SUMS' else Path(n)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    print('hash lists OK',len(checks))
    broad=np.load('data/keys.npz')
    fine=np.load('narrow/keys.npz')
    assert not broad['clean_delta'][:768,2].any()
    alltheta=np.concatenate([broad['theta'],fine['theta']]).reshape(-1,4)
    assert np.unique(alltheta,axis=0).shape==(6144,4)
    def distance(a,b):
        return np.linalg.norm(a-b,axis=-1)
    for name in ['results','narrow']:
        finegroup=name=='narrow'
        datadir='narrow'if finegroup else 'data'
        table=np.load(name+'/choice.npz')
        rec=np.load(name+'/vectors.npz')
        probe=np.load(datadir+'/probes.npy',mmap_mode='r')
        a=np.load(datadir+'/keys.npz')['theta']
        assert (a[:,0]!=a[:,1]).sum()==1536
        assert np.all(a[:768,0,0]!=a[:768,1,0]) and np.all(a[768:,0,1]!=a[768:,1,1])
        if finegroup:
            assert abs(a[:768,0,0]-a[:768,1,0]).max()<.076
            assert abs(a[768:,0,1]-a[768:,1,1]).max()<135.
        assert np.array_equal(probe[:,0,:2,:,4:],probe[:,1,:2,:,4:])
        assert np.all(np.any(probe[:,0,:2,:,:4]!=probe[:,1,:2,:,:4],axis=(2,3)))
        assert not table['commands_0'][...,0].any() and (table['blank_0'][...,0]==.5).all()
        components=np.load(name+'/components.npz')
        scores=[]
        work=np.load('data/outcomes.npz')
        u=work['bank'][:64,3]
        truth=np.load('narrow/work.npy') if finegroup else work['paired'][:,:,3]
        for k in rec.files:
            vec=rec[k].astype('d');base=vec[:2560]
            z=(vec-base.mean(0))/base.std(0).clip(1e-12)
            x=z[2560:].reshape(1536,2,4,8)
            A,Q=x[:,:,0],x[:,:,1]
            foil=Q[:,::-1] if finegroup else x[:,::-1,2]
            hit=(distance(Q,A)<distance(Q,foil)).mean(1)
            expected=table[k][:,0]if finegroup else table[k][:,:,0].mean(1)
            np.testing.assert_array_equal(hit,expected)
            if k.startswith('future_'):
                scores.append(hit)
                if not finegroup:
                    ids=np.load('results/near.npz')[k]
                    for i in range(0,1536,37):
                        for side in range(2):
                            for j,view in enumerate([1,3]):
                                n=distance(z[:2560],x[i,side,view]).argmin()
                                assert n==ids[i,side,j]
            # Compare a direct primal ridge solve with the server's dual implementation.
            b=z[:64]-z[:64].mean(0)
            beta=np.linalg.solve(b.T@b+.64*np.eye(8),b.T@(u-u.mean()))
            signals=[x[:,:,1],x[:,:,3]]
            if finegroup:signals.append((signals[0]+signals[1])/2)
            gap=truth[:,0]-truth[:,1]
            method,sd=k.rsplit('_',1)
            seed=[149,271,83].index(int(sd))
            for j,data in enumerate(signals):
                mu=(data@beta)
                regret=np.where((mu[:,0]-mu[:,1])*gap<0,abs(gap),0.)
                expected=components[method][seed,:,7+j if finegroup else 15+4*j]
                np.testing.assert_allclose(regret,expected,atol=1e-10)
        h=np.mean(scores,axis=0)
        for j,d in enumerate(['friction','stiffness']):
            v=h[j*768:(j+1)*768].mean()
            rows=list(csv.DictReader(open(name+'/primary.csv')))
            ref=[r for r in rows if r['group']==d and r.get('reference','blank')=='blank'][0]
            expected=float(ref['accuracy'])if finegroup else .5+float(ref['difference'])
            assert abs(v-expected)<1e-10
            print(name,d,'conflict',v)
        print('verified all 42 nearest-choice and work outputs',name)
if __name__=='__main__':verify()
