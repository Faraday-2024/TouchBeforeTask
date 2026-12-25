"""Pretraining only. Upload probes.npz to isolated compute directory. Do not copy the held choice records."""
from layout import *
import torch,time,copy
from torch import nn
from torch.nn import functional as F
class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv1d(3,24,15,4,7),nn.SiLU(),nn.Conv1d(24,32,9,4,4),nn.SiLU(),
            nn.Conv1d(32,32,7,4,3),nn.SiLU(),nn.Conv1d(32,16,5,2,2),nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(128,32),nn.SiLU(),nn.Linear(32,8))
    def forward(self,x):return self.encoder(x)
def prepare(visible,after,device):
    n=len(after);assert n%4==0
    mu=visible[:n].mean((0,1),dtype='d');sd=visible[:n].std((0,1),dtype='d').clip(1e-8)
    convert=lambda v:torch.as_tensor(((v-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32,device=device)
    x,y=convert(visible),convert(after)
    u=(torch.arange(n,device=device)//2)%2
    a,b,d=labels(after)
    to=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    means=lambda w:w.reshape(n,3,32,128).mean(-1).flatten(1)
    targets=dict(cross=to(b),rank=to(a),choice=to(d/max(1e-12,abs(d).mean())),recon=means(x[:n]),future=means(y),latent=y)
    return x,u,F.one_hot(u,2).float(),targets,mu,sd
def train(pack,mode,seed,steps=STEPS):
    x,action,tag,outcomes,mu,sd=pack
    device=x.device;num=len(action)
    draws,perm,_=schedule(num//4,seed,steps)
    batches=torch.as_tensor(draws,device=device)
    torch.manual_seed(seed)
    net=Writer().to(device)
    basis=mode.replace('_break','').replace('_shuffle','')
    width={'future':96,'recon':96,'latent':8}.get(basis,1)
    head=nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,width)).to(device)
    value=0.
    if mode!='random':
        target=outcomes[basis]
        if mode!=basis:target=target[torch.as_tensor(perm,device=device)]
        if mode=='latent':
            ref=copy.deepcopy(net).requires_grad_(False)
            old=list(ref.parameters());new=list(net.parameters())
        optimizer=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.002,fused=(device.type=='cuda'))
        for ix in batches.unbind():
            z=net(x[ix]);p=head(torch.cat([z,tag[ix]],1))
            y=target[ix]
            if basis in ('rank','cross'):
                sign=(y[:,None]-y[None,:]).sign()
                mask=(action[ix,None]==action[ix][None,:])&(sign!=0)
                loss=(F.softplus(-sign*(p-p.T))*mask).sum()/mask.sum().clamp_min(1)
            elif basis=='choice':
                loss=(F.softplus(-y.sign()*p[:,0])*y.abs()).mean()
            elif basis=='latent':
                with torch.no_grad():expected=ref(y)
                loss=F.mse_loss(p,expected)+.1*F.relu(1.-torch.sqrt(z.var(0)+1e-4)).mean()
            else:loss=F.mse_loss(p,y)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if mode=='latent':
                with torch.no_grad():torch._foreach_lerp_(old,new,.01)
        value=loss.item()
    with torch.no_grad():
        net.eval()
        z=torch.cat([net(t)for t in torch.split(x,64)]).cpu().numpy()
    assert z.shape==(len(x),8)and np.isfinite(z).all()and np.isfinite(value)
    return z,{k:v.detach().cpu()for k,v in net.state_dict().items()},value
def main():
    assert not Path('data/targets.npz').exists(),'candidate signals must not be in training directory'
    assert not Path('results/codes.npz').exists()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1);print(torch.__version__,torch.cuda.get_device_name())
    with np.load('data/probes.npz',allow_pickle=False)as z:data={k:z[k]for k in z.files}
    log=[];frozen={};start=time.monotonic()
    for cohort,k,s,t,vis,y in split(data):
        key=f'{cohort}_{k}'
        pk=prepare(vis,y,'cuda')
        frozen[key+'_train']=s;frozen[key+'_test']=t
        for m,v in simple(vis).items():frozen[key+'.'+m+'.0']=v
        state={'mean':torch.tensor(pk[-2]),'scale':torch.tensor(pk[-1])}
        for seed in SEEDS:
            for method in MODES:
                tag=key+'.'+method+'.'+str(seed)
                z,weights,loss=train(pk,method,seed)
                frozen[tag]=z;state[tag]=weights
                log.append(dict(cohort=cohort,fold=k,train=len(s),held=len(t),seed=seed,method=method,
                    last_loss=loss,sd=z[:4*len(s)].std(axis=0).mean()))
        torch.save(state,'results/'+key+'.pt')
        print(key,len(log),round(time.monotonic()-start,1),flush=True)
    save('results/fit.csv',log)
    with open('results/codes.npz','xb')as f:np.savez_compressed(f,**frozen)
    print('saved',len(log))
if __name__=='__main__':main()
