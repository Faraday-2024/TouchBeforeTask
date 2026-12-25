"""Train on source rows only. No readout tasks here. Save every code, model and head."""
from shared import *
import time,copy,os,sys
import torch
from torch import nn
from torch.nn import functional as F
BATCH=32
STEPS=200
DEVICE='cuda'
class Encode(nn.Module):
    def __init__(self,spatial=False):
        super().__init__()
        self.spatial=spatial
        if spatial:self.loc=nn.Linear(2944,6)
        else:
            self.w=nn.Parameter(torch.randn(6))
            self.b=nn.Parameter(.5*torch.randn(6))
        self.conv=nn.Sequential(nn.Conv1d(6,24,5,padding=2),nn.SiLU(),
             nn.Conv1d(24,24,5,2,2),nn.SiLU(),nn.Conv1d(24,24,3,padding=1),nn.SiLU())
        self.output=nn.Linear(48,8)
    def forward(self,x):
        if self.spatial:z=self.loc(x)
        else:
            v=x.unsqueeze(-1)
            z=(F.silu(v*self.w+self.b)-F.silu(self.b)).sum(2)/10
        z=self.conv(z.transpose(1,2).contiguous())
        return self.output(torch.cat([z.mean(2),torch.sqrt(z.var(2,unbiased=False)+1e-6)],1))
def head(out):return nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,out))
def asflt(x):return torch.as_tensor(x,dtype=torch.float32,device=DEVICE)
def prepare(raw):
    p=pack(raw)/64.
    return dict(early=asflt(p[:,16:80].copy()),pre=asflt(pack(raw[:,:16].mean(1,keepdims=True)).repeat(64,1)/64.),
                loc=asflt(raw[:,16:80].copy()/64.),late=asflt(p[:,80:].copy()))
def source(data,tr,mode,a):
    # Build only source supervision. Future for held-out data is never indexed below.
    jj=torch.as_tensor(tr,device=DEVICE)
    acts=torch.as_tensor(a if mode==2 else np.zeros(len(a),int),device=DEVICE)
    cond=F.one_hot(acts,2).float()
    s=data['early'][jj].sum(-1)*64
    l=data['late'][jj].sum(-1)*64
    def segments(y):return y.reshape(len(jj),8,8).mean(2)
    targets={'absolute':segments(l),'residual':segments(l)-s.mean(1,keepdim=True),'recon':segments(s),
             'latent':data['late'][jj],'rank':l.amax(1)}
    return jj,cond,targets
def fit(method,seed,data,pack0):
    jj,cond,targets=pack0
    tr_cond=cond[jj]
    lab=tr_cond.argmax(1)
    rng=np.random.default_rng(seed)
    steps=torch.as_tensor(rng.integers(0,len(jj),size=(STEPS,BATCH)),device=DEVICE)
    torch.manual_seed(seed)
    net=Encode(method=='spatial').to(DEVICE)
    dec=head(1 if method=='rank'else 8).to(DEVICE)
    inp=data[{'static':'pre','spatial':'loc'}.get(method,'early')]
    typ={'static':'absolute','spatial':'residual','res_shuf':'residual','abs_shuf':'absolute'}.get(method,method)
    mu=asflt(np.zeros((1,8)));sd=mu+1
    val=0.
    if method!='random':
        y=targets[typ]
        if method not in ['rank','latent']:
            mu=y.mean(0,keepdim=True)
            sd=y.std(0,unbiased=False,keepdim=True).clamp_min(1e-5)
            y=(y-mu)/sd
            if method.endswith('_shuf'):
                labels=lab.cpu().numpy()
                idx=np.arange(len(jj))
                for k in np.unique(labels):
                    q=np.where(labels==k)[0]
                    # Cyclic permutation of a random ordering avoids fixed points.
                    q=rng.permutation(q)
                    idx[q]=np.roll(q,1)
                assert (idx!=np.arange(len(jj))).all() and (labels[idx]==labels).all()
                y=y[torch.as_tensor(idx,device=DEVICE)]
        if method=='latent':
            ema=copy.deepcopy(net).requires_grad_(False)
            old=list(ema.parameters());new=list(net.parameters())
        opt=torch.optim.AdamW([*net.parameters(),*dec.parameters()],lr=.002,fused=(DEVICE=='cuda'))
        seq=inp[jj]
        for ii in steps.unbind():
            z=net(seq[ii])
            pred=dec(torch.cat([z,tr_cond[ii]],1))
            if method=='latent':
                with torch.no_grad():target=ema(y[ii])
                loss=F.mse_loss(pred,target)+.1*F.relu(1-(z.var(0)+1e-4).sqrt()).mean()
            elif method=='rank':
                v=y[ii]
                sign=(v[:,None]-v[None,:]).sign()
                same=((lab[ii,None]==lab[ii][None,:])&(sign!=0)).float()
                loss=(F.softplus(-sign*(pred-pred.T))*same).sum()/same.sum().clamp_min(1)
            else:loss=F.mse_loss(pred,y[ii])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if method=='latent':
                with torch.no_grad():torch._foreach_lerp_(old,new,.01)
        val=loss.item()
    with torch.no_grad():
        z=torch.cat([net.eval()(chunk)for chunk in inp.split(48)])
        output=dec.eval()(torch.cat([z,cond],1))
        if method in FORECAST:output=output*sd+mu
        z=z.cpu().numpy()
        out=output.cpu().numpy()
    assert np.isfinite(z).all()and np.isfinite(out).all()and np.isfinite(val)
    state=dict(enc={k:v.cpu()for k,v in net.state_dict().items()},dec={k:v.cpu()for k,v in dec.state_dict().items()},mu=mu.cpu(),sd=sd.cpu())
    return z,out,state,val
def main():
    assert not Path('results/codes.npz').exists()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    print(torch.__version__,torch.cuda.get_device_name())
    t0=time.monotonic()
    _,a,y,t=meta()
    data=prepare(load())
    codes={};heads={};train=[]
    for f,mode,c,tr,hold in splits(a,y):
        pack0=source(data,tr,mode,a)
        states={}
        for seed in SEEDS:
            for method in MODELS:
                key=datakey(f,method,seed)
                z,out,state,val=fit(method,seed,data,pack0)
                codes[key]=z
                if method in FORECAST:heads[key]=out
                states[key]=state
                train.append(dict(fold=f,method=method,seed=seed,last=val,std=np.mean(z[tr].std(0))))
            print('trained',f,c,mode,seed,round(time.monotonic()-t0,1),flush=True)
        torch.save(states,f'results/state{f}.pt')
    write('results/training.csv',train)
    np.savez_compressed('results/codes.npz',**codes)
    np.savez_compressed('results/heads.npz',**heads)
    print(len(codes),len(heads),round(time.monotonic()-t0,1))
if __name__=='__main__':main()
