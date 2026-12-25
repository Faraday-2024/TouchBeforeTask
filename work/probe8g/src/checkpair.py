"""Disjoint confirmation of matched layouts, source-only permutations, memory reload and residual tests."""
from verify import *
import torch
from network import Encoder
from double import switch
def costs(d,p):
    same=abs(d)*(np.where(d*p<0,1.,np.where(p==0,.5,0.)))
    return same
def main():
    torch.set_num_threads(1)
    # The other probe target has the same setting, different surface, and inverse pairing.
    for seed in [11,37,83]:
        u=switch(torch.arange(144),seed).numpy()
        for i in range(144):
            j=u[i^1]
            assert i//48!=j//48 and (i%48)//2==(j%48)//2 and i%2!=j%2 and u[j^1]==i
    z=load('results/pair_codes.npz');poses=load('data/pose.npz')['pose']
    arrays=load('results/pairs_predictions.npz')['data']
    heads=read('results/pairs_index.csv');details=iter(read('results/pairs_detail.csv'))
    last=None;error=0;count=0
    for i,h in enumerate(heads):
        f=h['fold'];m=h['method'];seed=h['seed']
        if last!=f:
            last=f
            names=[h['left'],h['right']]
            assert len(set(names))==2
            actions=[h['probe0'],h['probe1'],h['option0'],h['option1']]
            assert len(set(actions))==4
            pairs=np.array([[idx[t,u,v,a]for a in actions]for t in sorted(set(surfaces)-set(names))+names for u in keys for v in ('low','medium','high','max')])
            assert len(np.unique(pairs))==480
            ids=pairs[:,:2].flatten()
            assert np.array_equal(z['idx_'+f],ids)
            d=pks[pairs[:,2]]-pks[pairs[:,3]];d=d/abs(d[:72]).mean(0)
            state=torch.load('results/pairweights'+f+'.pt',map_location='cpu',weights_only=True)
            control={'blank':np.zeros((240,8))}
            for kind,x in [('energy',raw[ids,:64]),('pose_energy',poses[ids])]:
                s=x[:144].std((0,1)).clip(1e-8)
                steps=np.diff(x,axis=1)/s
                control[kind]=np.c_[np.sqrt((steps**2).mean(1)),np.sqrt((steps**2).mean((1,2))),np.sqrt((steps**2).sum(2)).max(1)]
                data=torch.tensor(((x-x[:144].mean((0,1)))/s).transpose(0,2,1).copy(),dtype=torch.float32)
                for k,v in state.items():
                    if ('.pose.' in k)!=(kind=='pose_energy'):continue
                    model=Encoder();model.load_state_dict(v['enc'])
                    with torch.no_grad():out=model.eval()(data).numpy()
                    dev=np.max(abs(z[k]-out)/(1+abs(z[k])))
                    assert dev<1e-4
                    error=max(error,dev);count+=1
        code=control[m]if m in control else z[f+'.'+m+'.'+seed]
        x=code[int(h['first'])::2]
        y=d[72:];p=ridge(x[:72],d[:72],x[72:],1)
        # 24 orthogonal indicator columns. Remove their projections on source data.
        A=np.tile(np.eye(24),(3,1));test=np.tile(np.eye(24),(2,1))
        beta=np.linalg.solve(A.T@A,A.T@np.c_[x[:72],d[:72]])
        diff=np.c_[x,d]-np.vstack([A,test])@beta
        table=test@beta[:,8:]
        aug=table+ridge(diff[:72,:8],diff[:72,8:],diff[72:,:8],1)
        eq(arrays[i],np.stack([y,p,table,aug],-1),i)
        for j in range(2):
            t=next(details)
            assert all(h[k]==t[k]for k in h)
            u=y[:,j];v=p[:,j];swap=np.roll(v,24)
            flip=np.roll(u,24)*u<0
            a=u[:24]-u[24:];b=v[:24]-v[24:]
            want={'cost':costs(u,v).mean(),'swapped':costs(u,swap).mean(),'flip':flip.mean(),
                'flip_total':np.mean(flip*costs(u,v)),'flip_swapped_total':np.mean(flip*costs(u,swap)),
                'order_num':costs(a,b).mean(),'magnitude':abs(a).mean(),
                'table':costs(u,table[:,j]).mean(),'augmented':costs(u,aug[:,j]).mean(),
                'table_mse':np.mean((u-table[:,j])**2),'mse':np.mean((u-aug[:,j])**2)}
            eq(np.array([float(t[k])for k in want]),np.array(list(want.values())),i)
    assert next(details,None)is None and count==900 and len(heads)==2160
    print('PASS independent CPU reload',count,'max normalized difference',error)
    print('PASS 2160 surface-pair designs, 4320 choice/swapped and residual comparisons. Cell permutation verified.')
if __name__=='__main__':main()
