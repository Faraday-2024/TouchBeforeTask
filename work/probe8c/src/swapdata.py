from collect import *
def main():
    original=np.load('reuse/first.npy')
    truth=np.load('reuse/params.npy')
    rng=np.random.default_rng(894913)
    new=np.empty_like(truth)
    low=np.array([.2,450,3,.003]);high=np.array([.96,1800,19,.009])
    m=model(0)
    both=np.empty((2,*original.shape),dtype='f')
    for i in range(len(new)):
        z=rng.random((2,4))
        if rng.random()<.5:
            r=np.exp(rng.uniform(np.log(.02),np.log(.40)))
            z[1]=1-abs(1-((z[0]+r*rng.normal(size=4))%2))
        new[i]=low+z*(high-low)
        for j in (0,1):
            cmd=np.zeros((T,4));cmd[:,:2]=original[i,j,:,4:]
            noise=rng.normal(size=(T,4))*[.032,.04,1.6e-5,1.6e-5]
            for a,params in enumerate((truth,new)):
                both[a,i,j,:,:4]=rollout(m,cmd,params[i,j])+noise
                both[a,i,j,:,4:]=cmd[:,:2]
    assert len(np.unique(np.vstack((new,truth)).reshape(-1,4),axis=0))==8192
    for probe in both:assert np.array_equal(probe[:,:,:,4:],original[:,:,:,4:])
    np.save('reuse/intervention.npy',both)
    np.save('reuse/substituted.npy',new)
    print('same commands',both.shape)
if __name__=='__main__':main()
