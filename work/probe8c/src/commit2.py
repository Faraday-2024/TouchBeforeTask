"""No access to paid measurements or target outcomes in this file."""
from shared import *
def signals():
    x=np.load('reuse/first.npy',mmap_mode='r')[:,:,:,4:]
    return (x[:,:,[19,39,79,99,119,134,149,159]]/[.0034,.0036]).reshape(B,2,16),np.max(abs(x[:,:,:,0]),axis=2)/.0034
def compute():
    demo=np.load('data/demo.npy')
    initial=dict(np.load('reuse/initial.npz'))
    cmd,amp=signals();pick={};gains={}
    for prefix in ['results','reuse']:
        calibration=np.load(prefix+'/calibration.npy')
        params=dict(np.load(prefix+'/actors.npz'))
        for i,label in enumerate(params['names']):
            k,mode=label.split('__')
            if k not in initial:continue
            if prefix=='results' and mode!='full':continue
            z,beta,center,_,_=fit_small(initial[k],demo)
            x,gap=posterior(z,cmd,beta,center,mode)
            gain=net({j:v[i]for j,v in params.items()if j!='names'},x)
            base='direct' if prefix=='results' else 'replay'
            name=(base if mode=='full' else mode)+'__'+k
            gains[name]=gain
            chosen=[];marg=[];weak=[]
            for j,c in enumerate(price):
                scale,t,h,w=calibration[i,j]
                chosen.append(select(gain,scale,c))
                marg.append(simple(gap,amp,t))
                weak.append(simple(gap,amp,h,w))
            pick[name]=np.array(chosen,dtype='u1')
            if mode=='full':
                pick[base+'Margin__'+k]=np.array(marg,dtype='u1')
                pick[base+'Weak__'+k]=np.array(weak,dtype='u1')
    assert len(pick)==30 and all(v.shape==(5,B,2)for v in pick.values())
    return pick,gains
def fit_small(v,demo):
    z=(v.astype(float)-v[:N].astype(float).mean(0))/v[:N].astype(float).std(0).clip(1e-12)
    t=z[:64]-z[:64].mean(0)
    y=(demo-demo.mean(0))/demo.std(0)
    beta=t.T@np.linalg.solve(t@t.T+.64*np.eye(64),y)
    return z[N:].reshape(B,2,8),beta,z[:64].mean(0),v[:N].astype(float).mean(0),v[:N].astype(float).std(0).clip(1e-12)
if __name__=='__main__':
    verify('reuse/controller.sha256')
    pick,g=compute()
    np.savez_compressed('reuse/decisions.npz',**pick)
    np.savez('reuse/gains.npz',**g)
    print('locked',len(pick))
