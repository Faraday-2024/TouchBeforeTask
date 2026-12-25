"""Matched rank control. Fixed training algorithm receives only permuted source targets."""
import train
from shared import *
import torch,time
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    t=time.monotonic()
    print(torch.cuda.get_device_name())
    w,_=data();rows=[];codes={}
    for g,tr,te,_,_ in paired():
        f=g['fold']
        x,target,cond,tags,mean,sd=train.prepare(w[np.r_[tr.ravel(),te.ravel()],:64],w[tr.ravel(),64:])
        state={}
        for seed in train.SEEDS:
            rng=np.random.default_rng(seed)
            rng.integers(0,len(tr.ravel()),(train.STEPS,train.BATCH))
            idx=np.arange(len(tr.ravel()))
            for j in range(2):
                order=rng.permutation(idx[j::2])
                idx[order]=np.roll(order,1)
            assert (idx!=np.arange(len(idx))).all() and (idx%2==np.arange(len(idx))%2).all()
            y={'rank':target['rank'][torch.as_tensor(idx,device=train.DEVICE)]}
            z,weights,loss=train.fit('rank',seed,(x,y,cond,tags,mean,sd))
            key=f'{f}.rank_shuf.{seed}';codes[key]=z;state[key]=weights
            rows.append(dict(fold=f,seed=seed,loss=loss))
        torch.save(state,f'results/ctrl{f}.pt')
    save('results/ctrl_train.csv',rows)
    np.savez_compressed('results/ctrl_codes.npz',**codes)
    print('done',len(rows),round(time.monotonic()-t,1))
if __name__=='__main__':main()
