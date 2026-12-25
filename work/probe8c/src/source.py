"""Learn no representations here. Reveal only source-task labels on source objects."""
from collect import *
from evaluate import features
def main():
    old=Path('../08a_sensory/data')
    bank=np.load(old/'held.npz')['w'][:64]
    c=controls();m=[model(j)for j in range(7)]
    def evaluate(theta):
        a,b,d=[rollout(m[j],c[j],theta) for j in (4,5,6)]
        return [abs(a[-1,2])*1e3,-b[-10:,3].mean()*1e3,np.ptp(d[99:135,3])*1e3]
    theta=np.load('data/params.npy')[:5120].reshape(-1,4)
    y=np.array([evaluate(t)for t in theta]).reshape(5120,2,3)
    np.savez('data/source.npz',demo=bank,y=y)
    print('source feedback',y.shape)
    x=np.concatenate([np.load(old/'experience.npz')['x'][:2560]]+[np.load('data/'+f+'.npy').reshape(-1,160,6)for f in ['first','training','paid']])
    allv=features(x)
    assert len(x)==59904
    for chunk,l,r in [('seen',0,16896),('trainmore',16896,47616),('testmore',47616,59904)]:
        np.savez('results/basic_'+chunk+'.npz',**{k+'_0':allv[k][l:r]for k in ['pca8','summary8']})
    print('source baselines',x.shape)
if __name__=='__main__':main()
