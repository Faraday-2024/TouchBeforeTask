"""Two unseen surfaces at the same nominal setting. Matched swap with source-only targets."""
from core import *
from network import packed,fit
import torch,time
METHODS2=['rank','cross','cell','pose','cross_break']
def splits2():
    _,surf,moves,grid=meta()
    for i,h in enumerate(itertools.combinations(range(5),2)):
        order=sorted(set(range(5))-set(h))+list(h)
        for j,p in enumerate(itertools.combinations(range(4),2)):
            o=sorted(set(range(4))-set(p))
            data=grid[order][:,list(p)+o,:].transpose(0,2,1).reshape(120,4)
            assert np.array_equal(np.sort(data.flatten()),np.arange(480))
            yield dict(fold=i*6+j,pair=i,left=surf[h[0]],right=surf[h[1]],probe0=moves[p[0]],probe1=moves[p[1]],option0=moves[o[0]],option1=moves[o[1]]),data[:72,:2],data[72:,:2],data[:72,2:],data[72:,2:]
def switch(score,seed):
    rng=np.random.default_rng(seed+714)
    shift=rng.integers(1,3,24)
    index=np.arange(72);a=index%24
    mate=24*((index//24+shift[a])%3)+a
    perm=np.empty(144,dtype=int)
    perm[::2]=np.argsort(mate)*2;perm[1::2]=mate*2+1
    assert np.array_equal(np.sort(perm),np.arange(144))
    assert np.all(perm%48==np.arange(144)%48) and np.all(perm//48!=np.arange(144)//48)
    assert np.array_equal(perm[perm[::2]+1],np.arange(1,144,2))
    return score[torch.as_tensor(perm,device=score.device)]
def inputs(w,x):
    mu=x[:144].mean((0,1));sd=x[:144].std((0,1)).clip(1e-8)
    pos=torch.as_tensor(((x-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32,device=w[0].device)
    return pos,w[1],w[2],w[3],mu,sd
def main():
    torch.set_num_threads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    print(torch.__version__,torch.cuda.get_device_name())
    assert not Path('results/pair_codes.npz').exists()
    wrench=data()[0];pose=load('data/pose.npz')['pose'];assert pose.shape==(480,64,6)
    start=time.monotonic();records=[];frozen={}
    for g,tr,te,_,_ in splits2():
        f=g['fold'];ids=np.r_[tr.ravel(),te.ravel()]
        pack=packed(wrench[ids,:64],wrench[tr.flatten(),64:],'cuda')
        arm=inputs(pack,pose[ids])
        frozen[f'idx_{f}']=ids;states={}
        for seed in SEEDS:
            swap=(pack[0],switch(pack[1],seed),*pack[2:])
            for method in METHODS2:
                batch=swap if method=='cell' else arm if method=='pose' else pack
                goal='cross' if method in ['cell','pose'] else method
                z,state,loss=fit(goal,seed,batch)
                key=f'{f}.{method}.{seed}'
                frozen[key]=z;states[key]=state
                records.append(dict(fold=f,method=method,seed=seed,last_loss=loss,code_sd=z[:144].std(axis=0).mean()))
        torch.save(states,f'results/pairweights{f}.pt')
        print('fold',f,round(time.monotonic()-start,1),flush=True)
    save('results/pair_fit.csv',records)
    np.savez_compressed('results/pair_codes.npz',**frozen)
    print('saved',len(records),len(frozen))
if __name__=='__main__':main()
