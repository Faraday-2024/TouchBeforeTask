"""Task-specific relabeling on old, paired physical outcomes. No new test trajectories."""
from shared import *
from learn import optimize
from calibrate import pick_simple,SCALE
def transfer(source,x,y):
    u=x.mean(0);s=x.std(0)
    d=(x-u)/s
    a=(y-y.mean(0))/y.std(0)
    b=np.linalg.solve(d.T@d+.01*len(x)*np.eye(x.shape[1]),d.T@a)
    return (((source-u)/s)@b)*y.std(0)+y.mean(0)
def data():
    feedback=np.load('data/source.npz')
    demo=np.load('data/demo.npy');outcome=transfer(feedback['y'],feedback['demo'],demo)
    x=feedback['demo']
    cross=np.array([transfer(x[i],np.delete(x,i,0),np.delete(demo,i,0))for i in range(len(x))])
    print('leave-one-out R2',1-((cross-demo)**2).sum(0)/((demo-demo.mean(0))**2).sum(0))
    cmd,amp=directions()
    initial=load('seen');extra=load('trainmore')
    xs=[];ys=[];vals=[];schedule=[]
    for k,mode in policy_list(initial):
        if not k.startswith('future_'):continue
        z,b,center,m,s=fit(initial[k],demo)
        z=z[:S]
        future=((extra[k]-m)/s).reshape(S,2,3,8)
        d=decisions(z,future,b,center)
        use=outcome
        if mode=='permute':
            rng=np.random.default_rng(8911+int(k.split('_')[-1]))
            use=np.concatenate([rng.permutation(h.reshape(-1,2)).reshape(h.shape)for h in [outcome[:L],outcome[L:]]])
        loss=losses(d,use,demo)
        x,gap=posterior(z,cmd[:S],b,center,mode)
        y=loss[:L,:,:1]-loss[:L,:,1:]
        xs.append(x[:,:L].reshape(-1,x.shape[-1]))
        ys.append(np.stack([y,y[...,perm]]).reshape(-1,7).astype('f'))
        vals.append((x[:,L:],gap[L:],loss[L:]))
        schedule.append(k+'__'+mode)
    return np.stack(xs),np.stack(ys),schedule,vals,amp[L:S]
def train():
    x,y,names,valid,amp=data()
    p=optimize(x,y)
    np.savez('reuse/actors.npz',names=np.array(names),**p)
    # Calibrate on source tasks only. Run simple alternatives once per full pathway.
    np.savez('reuse/validation.npz',amp=amp,x=np.stack([v[0]for v in valid]),gap=np.stack([v[1]for v in valid]),loss=np.stack([v[2]for v in valid]))
    print('policies frozen',len(names))
def main():
    trained=dict(np.load('reuse/actors.npz'))
    va=dict(np.load('reuse/validation.npz'))
    records=[]
    for i,key in enumerate(trained['names']):
        model={k:v[i]for k,v in trained.items()if k!='names'}
        loss=va['loss'][i]
        gain=net(model,va['x'][i])
        coeffs=pick_simple(va['gap'][i],va['amp'],loss)
        arr=[]
        for j,c in enumerate(price):
            val=loss+c*count
            scores=[pulled(val,select(gain,s,c)).mean()for s in SCALE]
            scale=SCALE[int(np.argmin(scores))]
            arr.append([scale,*coeffs[j]])
        records.append(arr)
    np.save('reuse/calibration.npy',np.array(records))
    print('parameters',np.shape(records))
if __name__=='__main__':
    train()
    main()
