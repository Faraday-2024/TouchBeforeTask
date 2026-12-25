from collect import *
def main():
    c=controls();m=[model(j)for j in range(7)]
    rng=np.random.default_rng(840031)
    X=[];W=[];ids=[]
    for i in range(768):
        theta=rng.uniform([.20,450,3,.003],[.96,1800,19,.009])
        noise=rng.normal(size=(T,4))*[.032,.040,1.6e-5,1.6e-5]
        jig=rng.uniform(-.00020,.00020)*np.sin(rng.uniform(.06,.22)*t)*ramp(50,44)
        feel=[]
        for ood in [False,True]:
            p=c[0].copy()
            for k in (0,1):
                if ood:scale=rng.uniform(.63,.80)if rng.random()<.5 else rng.uniform(1.20,1.38)
                else:scale=rng.uniform(.84,1.16)
                p[:,k]*=scale
            p[:,0]+=jig
            feel.append(np.column_stack((rollout(m[0],p,theta)+noise,p[:,:2])))
        X.append(feel);ids.append(theta)
        a,b,d=[rollout(m[j],c[j],theta)for j in (4,5,6)]
        W.append([abs(a[-1,2])*1e3,-b[-10:,3].mean()*1e3,np.ptp(d[99:135,3])*1e3])
    np.save('data/new_x.npy',np.array(X,'f'))
    np.savez('data/new_held.npz',w=np.array(W),meta=np.array(ids))
    print('paired contact',np.shape(X),'outcome',np.shape(W))
if __name__=='__main__':main()
