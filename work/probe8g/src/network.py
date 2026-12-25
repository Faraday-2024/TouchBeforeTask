"""Only train probe consequences. No candidate action data in fit. Encoder sees 64 x 6 standardized signals."""
from core import *
import torch,time
from torch import nn
from torch.nn import functional as F
STEPS=160
BATCH=32
METHODS=['rank','cross','cross_break','choice','choice_break','choice_shuffle']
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

def packed(prefix,later,device):
    n=len(later)
    assert n%2==0 and prefix.shape[1:]==later.shape[1:]==(64,6)
    mu=prefix[:n].mean((0,1));sd=prefix[:n].std((0,1)).clip(1e-8)
    def convert(x):return torch.tensor(((x-mu)/sd).transpose(0,2,1).copy(),device=device,dtype=torch.float32)
    x=convert(prefix);y=convert(later)
    tags=torch.arange(n,device=device)%2
    score=(y[:,:,1:]-y[:,:,:-1]).square().mean((1,2)).sqrt()
    return x,score,tags,F.one_hot(tags,2).float(),mu,sd
def permutation(n,rng):
    m=n//2;s=rng.permutation(m)
    p=np.empty(m,dtype=int);p[s]=np.roll(s,1)
    paired=np.empty(n,dtype=int)
    paired[::2]=2*p+1;paired[1::2]=2*np.argsort(p)
    i=np.arange(n)
    assert np.array_equal(paired[paired],i) and np.all(paired%2!=i%2) and np.all(paired//2!=i//2)
    whole=i.copy()
    for j in [0,1]:
        k=rng.permutation(i[j::2]);whole[k]=np.roll(k,1)
    assert np.all(whole%2==i%2) and np.all(whole!=i)
    return paired,whole
def target(score,method,paired,whole):
    dev=score.device;n=len(score)
    mate=torch.arange(n,device=dev)^1
    matched=score[torch.as_tensor(paired,device=dev)]if method.endswith('break')else score[mate]
    if method=='rank':return score
    if method.startswith('cross'):return matched
    assert method.startswith('choice')
    diff=matched-score
    if method.endswith('shuffle'):diff=diff[torch.as_tensor(whole,device=dev)]
    return diff/diff.abs().mean().clamp_min(1e-8)
def fit(method,seed,pack,steps=STEPS):
    x,score,tags,cond,_,_=pack
    device=x.device;n=len(tags);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    it=torch.as_tensor(rng.integers(0,n,(steps,BATCH)),device=device)
    net=Encoder().to(device)
    dec=head(1).to(device)
    y=target(score,method,*permutation(n,rng))
    opt=torch.optim.AdamW([*net.parameters(),*dec.parameters()],lr=.002,fused=(device.type=='cuda'))
    for ii in it.unbind():
        z=net(x[ii]);out=dec(torch.cat((z,cond[ii]),1))
        v=y[ii]
        if method.startswith('choice'):
            loss=(F.softplus(-out[:,0]*v.sign())*v.abs()).mean()
        else:
            sign=(v[:,None]-v[None,:]).sign()
            ok=(tags[ii,None]==tags[ii][None,:]).float()*(sign!=0).float()
            loss=(F.softplus(-(out-out.T)*sign)*ok).sum()/ok.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.inference_mode():z=net.eval()(x).cpu().numpy()
    value=loss.item()
    assert z.shape==(len(x),8)and np.isfinite(z).all()and np.isfinite(value)
    return z,dict(enc={k:v.detach().cpu()for k,v in net.state_dict().items()},head={k:v.detach().cpu()for k,v in dec.state_dict().items()}),value
def main():
    assert not Path('results/frozen.npz').exists()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(1)
    print(torch.__version__,torch.cuda.get_device_name())
    w,_=data()
    stored={};log=[];start=time.monotonic()
    for g,tr,te,_,_ in paired():
        f=g['fold']
        ids=np.r_[tr.ravel(),te.ravel()]
        batch=packed(w[ids,:64],w[tr.ravel(),64:],'cuda')
        states=dict(mean=torch.tensor(batch[-2]),scale=torch.tensor(batch[-1]))
        stored[f'idx_{f}']=ids
        for seed in SEEDS:
            for method in METHODS:
                key=f'{f}.{method}.{seed}'
                z,state,loss=fit(method,seed,batch)
                stored[key]=z;states[key]=state
                log.append(dict(fold=f,method=method,seed=seed,loss=loss,source_std=z[:192].std(0).mean()))
        torch.save(states,f'results/weights{f}.pt')
        print('done fold',f,round(time.monotonic()-start,1),flush=True)
    save('results/fit.csv',log)
    np.savez_compressed('results/frozen.npz',**stored)
    print('wrote',len(log),len(stored),round(time.monotonic()-start,1))
if __name__=='__main__':main()
