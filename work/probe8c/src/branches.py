"""Scoring only. Test action choices are locked. Verify a replay reading paid cells only."""
from shared import *
from evaluate import features
def replay(first,more,action):
    n=len(first)
    out=first.copy()
    consumed=np.zeros(n,int)
    for side in (0,1):
        for kind in (0,1,2):
            use=(action==(kind*2+1+side))|((action==7)&(kind==2))
            obs=more[use,side,kind]
            if kind==0:out[use,side]=(out[use,side]+obs)/2
            else:out[use,side]=obs
            consumed[use]+=1
    assert np.array_equal(consumed,count[action])
    return out[:,0]-out[:,1]
def branches():
    seen=load('seen')
    more=load('testmore')
    for k in sorted(seen):yield k,seen[k],more[k]
    # Large-memory & blind fixed baselines receive the same 64 labels.
    raw=np.concatenate([np.load('../08a_sensory/data/experience.npz')['x'][:N]]+[np.load('data/'+f+'.npy').reshape(-1,160,6)for f in ['first','paid']])
    baseline=features(raw)
    for k in ('raw','commands','blank'):
        v=baseline[k]
        yield k+'_0',v[:N+T*2],v[N+T*2:]
def run():
    verify('results/locked.sha256')
    demo=np.load('data/demo.npy')
    locked=dict(np.load('results/locked.npz'))
    forecast=dict(np.load('results/forecast.npz'))
    predictions={};audits=0
    for k,raw,extra in branches():
        z,beta,center,m,s=fit(raw,demo)
        future=((extra-m)/s).reshape(B,2,3,-1)
        pred=decisions(z[S:],future,beta,center)
        if k in forecast:
            first=(z[S:]-center)@beta
            assert np.allclose(first,forecast[k],atol=1e-10)
            after=(future-center)@beta
            for key,bycost in locked.items():
                if not key.startswith(k+'__'):continue
                for actions in bycost:
                    for j in range(2):
                        use=actions[:,j]
                        got=replay(first[:,:,j],after[:,:,:,j],use)
                        assert np.allclose(got,pred[np.arange(B),j,use],atol=1e-10)
                        audits+=B
        predictions[k]=pred
    assert len(predictions)==47 and audits==144*5*2*B
    print('verified selected-only readouts',audits)
    np.savez('results/branches.npz',**predictions)
if __name__=='__main__':run()
