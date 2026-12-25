"""Write task-blind raw-pressure memories. Run on a single Slurm GPU from project root."""
from common import *
import torch, time, copy, os
from torch import nn
from torch.nn import functional as F
dev='cuda'
steps=250
batch=32
class Encoder(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(d,32,1),nn.GELU(),nn.Conv1d(32,32,5,2,2),nn.GELU(),nn.Conv1d(32,32,5,2,2),nn.GELU())
        self.out=nn.Linear(64,8)
    def forward(self,x):
        h=self.layers(x)
        return self.out(torch.cat([h.mean(-1),(h.var(-1,unbiased=False)+1e-5).sqrt()],1))
def decode(d):
    return nn.Sequential(nn.Linear(10,64),nn.GELU(),nn.Linear(64,d))
def pca(m,tr):
    m=m.astype('d')
    h=m-m[tr].mean(0)
    # Source Gram matrix avoids an unnecessary full-channel covariance.
    e,v=np.linalg.eigh(h[tr]@h[tr].T)
    q=h[tr].T@v[:,-8:]/np.sqrt(np.maximum(e[-8:],1e-10))
    return (h@q).astype('f')
def prep(x,tr,a,y):
    keep=np.flatnonzero((x[:,16:80][tr]!=0).any((0,1)))
    assert len(keep)>8
    raw=x[:,:,keep].transpose(0,2,1).copy()
    agg=raw[:,:,16:80].sum(1,dtype='d')
    diff=np.diff(agg,axis=1)
    totals=np.stack([agg.mean(1),agg.std(1),agg.min(1),agg.max(1),*np.quantile(agg,[.05,.95],axis=1),
                     np.sqrt((diff**2).mean(1)),np.abs(diff).mean(1)],1).astype('f')
    sig=np.arcsinh(raw/10.)
    base=sig[:,:,:16].mean(2,keepdims=True)
    early,late=sig[:,:,16:80].copy(),sig[tr,:,80:].copy()
    mean=early.mean(2)
    controls=dict(pca=pca(mean,tr),pre_pca=pca(base[:,:,0],tr),total=totals,full=mean,blank=np.zeros((300,8),'f'))
    x0=torch.from_numpy(early).to(dev)
    b=torch.from_numpy(base).to(dev)
    later=torch.from_numpy(late).to(dev)
    train=torch.as_tensor(tr,device=dev)
    lab=torch.as_tensor(a[tr],device=dev)
    one=F.one_hot(lab,2).float()
    def compress(v):return v.reshape(len(v),v.shape[1],8,8).mean(-1).flatten(1)
    peak=torch.tensor(raw[tr,:,80:].sum(1).max(1),device=dev)
    ylate=compress(later)
    yd=compress(later-b[train])
    w=np.array([(y[tr]==s)&(a[tr]!=k) for s,k in zip(y[tr],a[tr])],dtype='f')
    assert np.all(w.sum(1)==30) and not np.any(np.diag(w))
    targets=dict(future=ylate,recon=compress(x0[train]),delta=yd,pre=ylate,latent=later,rank=peak,weak=torch.tensor(w/30,device=dev)@ylate)
    inputs=dict(main=x0,delta=(x0-b).contiguous(),pre=b.expand_as(x0).contiguous())
    return keep,controls,(train,lab,one,inputs,targets)
def fit(key,seed,pack):
    train,lab,one,inputs,targets=pack
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    batches=torch.tensor(rng.integers(0,len(train),size=(steps,batch)),device=dev)
    inp=inputs['delta' if key.startswith('delta')else 'pre' if key=='pre'else 'main']
    net=Encoder(inp.size(1)).to(dev)
    head=None
    if key!='random':
        if key in ('shuffle','delta_shuffle'):
            y=targets['future' if key=='shuffle' else 'delta']
            idx=np.arange(len(train))
            labels=lab.cpu().numpy()
            for k in (0,1):
                q=np.where(labels==k)[0]
                idx[q]=rng.permutation(q)
            y=y[torch.as_tensor(idx,device=dev)]
        else:y=targets[key]
        d=8 if key=='latent'else 1 if key=='rank'else y.size(1)
        head=decode(d).to(dev)
        if key=='latent':
            ema=copy.deepcopy(net).requires_grad_(False)
            emap=list(ema.parameters());p=list(net.parameters())
        opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.002,fused=True)
        seq=inp[train]
        for ii in batches.unbind():
            z=net(seq[ii])
            pred=head(torch.cat([z,one[ii]],dim=1))
            if key=='rank':
                v=y[ii]
                sign=torch.sign(v[:,None]-v[None,:])
                mask=(lab[ii,None]==lab[ii][None,:]).float()*(sign!=0).float()
                loss=(F.softplus(-sign*(pred-pred.T))*mask).sum()/mask.sum().clamp_min(1)
            elif key=='latent':
                with torch.no_grad(): goal=ema(y[ii])
                loss=F.mse_loss(pred,goal)+.1*F.relu(1-(z.var(0)+1e-4).sqrt()).mean()
            else:loss=F.mse_loss(pred,y[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if key=='latent':
                with torch.no_grad():torch._foreach_lerp_(emap,p,.01)
        last=loss.detach().item()
    else:last=0.
    with torch.no_grad():codes=net.eval()(inp).cpu().numpy()
    assert np.isfinite(codes).all() and np.isfinite(last),(key,seed,last)
    return codes,last,net.state_dict()
def main():
    assert not Path('results/memory.npz').exists()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    print('torch',torch.__version__,torch.cuda.get_device_name(),flush=True)
    t0=time.monotonic()
    _,y,a,c=meta()
    x=loadx()
    codes={};metrics=[];states={}
    for f,s,t,tr,te in split(y,a,c):
        keep,controls,pack=prep(x,tr,a,y)
        print('fold',f,s,t,len(keep),'elapsed',round(time.monotonic()-t0,1),flush=True)
        codes['keep_'+str(f)]=keep
        for k,v in controls.items():codes[f'{k}_{f}_0']=v
        for seed in seeds:
            for key in trained:
                code,loss,state=fit(key,seed,pack)
                codes[f'{key}_{f}_{seed}']=code
                states[f'{key}_{f}_{seed}']={k:v.cpu()for k,v in state.items()}
                metrics.append(dict(fold=f,method=key,seed=seed,nchannel=len(keep),last=loss,std=float(np.mean(code[tr].std(0)))))
            print('done',f,seed,round(time.monotonic()-t0,1),flush=True)
        torch.save({k:v for k,v in states.items()if k.split('_')[-2]==str(f)},f'results/fold{f}.pt')
    savecsv('results/training.csv',metrics)
    np.savez_compressed('results/memory.npz',**codes)
    print('finished',len(metrics),round(time.monotonic()-t0,1))
if __name__=='__main__':main()
