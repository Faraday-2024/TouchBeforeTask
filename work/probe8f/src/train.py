"""Fold-local memory writer. No option data, future task labels, surface, mass or trajectory metadata enter fit()."""
from shared import *
import torch, time, copy
from torch import nn
from torch.nn import functional as F
SEEDS=[11,37,83]
MODELS=['future','shuffle','recon','delta','latent','rank','random']
STEPS=160
DEVICE='cuda'
BATCH=32
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(6,32,5,padding=2),nn.SiLU(),
              nn.Conv1d(32,24,5,stride=2,padding=2),nn.SiLU(),
              nn.Conv1d(24,12,3,padding=1),nn.SiLU(),nn.AvgPool1d(4))
        self.out=nn.Sequential(nn.Linear(12*8,32),nn.SiLU(),nn.Linear(32,8))
    def forward(self,x):
        return self.out(self.conv(x).flatten(1))
def head(n):return nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,n))
def prepare(visible,feedback):
    # visible can also include the held probe prefixes. Only feedback of the source is accepted.
    n=len(feedback)
    assert visible.shape[1:]==feedback.shape[1:]==(64,6)and n%2==0
    mu=visible[:n].mean((0,1));sd=np.maximum(visible[:n].std((0,1)),1e-8)
    def convert(x):return torch.tensor(((x-mu)/sd).transpose(0,2,1).copy(),device=DEVICE,dtype=torch.float32)
    x=convert(visible);y=convert(feedback)
    tags=torch.arange(n,device=DEVICE)%2
    cond=F.one_hot(tags,2).float()
    grouped=lambda v:v.reshape(len(v),6,8,8).mean(3)
    targets=dict(future=grouped(y).flatten(1),recon=grouped(x[:n]).flatten(1),
                 delta=(grouped(y)-x[:n].mean(2,keepdim=True)).flatten(1),
                 latent=y,rank=(y[:,:,1:]-y[:,:,:-1]).square().mean((1,2)).sqrt())
    return x,targets,cond,tags,mu,sd
def fit(method,seed,pack):
    x,targets,cond,tags,mu,sd=pack
    n=len(cond);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    it=torch.as_tensor(rng.integers(0,n,(STEPS,BATCH)),device=DEVICE)
    net=Encoder().to(DEVICE)
    dec=head({'latent':8,'rank':1}.get(method,48)).to(DEVICE)
    value=0.
    if method!='random':
        if method=='shuffle':
            ix=np.arange(n)
            for k in [0,1]:
                j=rng.permutation(np.arange(k,n,2))
                ix[j]=np.roll(j,1)
            assert (ix!=np.arange(n)).all()and (ix%2==np.arange(n)%2).all()
            y=targets['future'][torch.tensor(ix,device=DEVICE)]
        else:y=targets[method]
        if method=='latent':
            ema=copy.deepcopy(net).requires_grad_(False)
            old=list(ema.parameters());new=list(net.parameters())
        opt=torch.optim.AdamW([*net.parameters(),*dec.parameters()],lr=.002,fused=(DEVICE=='cuda'))
        for ii in it.unbind():
            z=net(x[ii]);out=dec(torch.cat((z,cond[ii]),1))
            if method=='latent':
                with torch.no_grad():target=ema(y[ii])
                loss=F.mse_loss(out,target)+.1*F.relu(1.-(z.var(0)+1e-4).sqrt()).mean()
            elif method=='rank':
                score=y[ii]
                sign=(score[:,None]-score[None,:]).sign()
                ok=(tags[ii,None]==tags[ii][None,:]).float()*(sign!=0).float()
                loss=(F.softplus(-(out-out.T)*sign)*ok).sum()/ok.sum().clamp_min(1)
            else:loss=F.mse_loss(out,y[ii])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if method=='latent':
                with torch.no_grad():torch._foreach_lerp_(old,new,.01)
        value=loss.item()
    with torch.inference_mode():z=net.eval()(x).cpu().numpy()
    assert z.shape==(len(x),8) and np.isfinite(z).all()and np.isfinite(value)
    return z,dict(enc={k:v.detach().cpu()for k,v in net.state_dict().items()},head={k:v.detach().cpu()for k,v in dec.state_dict().items()}),value
def main():
    assert not Path('results/codes.npz').exists()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(1)
    print(torch.__version__,torch.cuda.get_device_name())
    w,_=data()
    all_codes={};log=[];start=time.monotonic()
    for g,tr,te,_,_ in paired():
        f=g['fold']
        ids=np.r_[tr.ravel(),te.ravel()]
        batch=prepare(w[ids,:64],w[tr.ravel(),64:])
        states=dict(mean=torch.tensor(batch[-2]),scale=torch.tensor(batch[-1]))
        all_codes[f'idx_{f}']=ids
        for seed in SEEDS:
            for method in MODELS:
                key=f'{f}.{method}.{seed}'
                z,state,loss=fit(method,seed,batch)
                all_codes[key]=z
                states[key]=state
                log.append(dict(**g,method=method,seed=seed,loss=loss,source_std=z[:192].std(0).mean()))
        torch.save(states,f'results/state{f}.pt')
        print('done fold',f,round(time.monotonic()-start,1),flush=True)
    save('results/training.csv',log);np.savez_compressed('results/codes.npz',**all_codes)
    print('wrote',len(log),len(all_codes),round(time.monotonic()-start,1))
if __name__=='__main__':main()
