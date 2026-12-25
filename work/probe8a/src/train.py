"""Pretraining only. The held action file is never opened in this program."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,copy,time,hashlib,csv
from pathlib import Path
from torch.utils import deterministic
N=2560
STEPS=600
B=256
SEEDS=(83,149,271)
METHODS=['random','reconstruct','latent','future','feedback','rank','shuffle']
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for i,j in [(6,32),(32,48),(48,64),(64,64)]:
            layers.extend([nn.Conv1d(i,j,5,2,2),nn.BatchNorm1d(j),nn.GELU()])
        self.net=nn.Sequential(*layers,nn.Flatten(),nn.Linear(640,96),nn.GELU(),nn.Linear(96,8))
    def forward(self,x):return self.net(x)
def normalize(v):
    a=v[:N].mean((0,1),keepdim=True);s=v[:N].std((0,1),keepdim=True).clamp_min(1e-7)
    return (v-a)/s,a,s
def head(n):
    return nn.Sequential(nn.Linear(8,128),nn.GELU(),nn.Linear(128,n))
def penalty(z):
    z=z-z.mean(0)
    c=z.T@z/(len(z)-1)
    v=c.diagonal()
    return .35*F.relu(1.-(v+1.e-4).sqrt()).mean()+.01*(c-c.diag().diag()).square().sum()/8
def fit(method,seed,x,y,u,idx,mask,perm,device):
    torch.manual_seed(seed)
    model=Encoder().to(device)
    target=copy.deepcopy(model).requires_grad_(False)
    k={'reconstruct':960,'future':3*160*4,'latent':8}.get(method,3)
    h=head(k).to(device)
    opt=torch.optim.AdamW(list(model.parameters())+list(h.parameters()),lr=.0015,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00008)
    metrics=[];start=time.perf_counter()
    for step in range(0 if method=='random' else STEPS):
        i=idx[step]
        a=x[i]
        if method=='latent':
            z=model(a.masked_fill(mask[step],0))
            with torch.no_grad():
                wanted=target(a)
                wanted=(wanted-wanted.mean(0))/(wanted.std(0)+1.e-4)
            loss=F.mse_loss(h(z),wanted)+penalty(z)
        else:
            z=model(a);pred=h(z)
            if method=='reconstruct':loss=F.mse_loss(pred,a.flatten(1))
            if method=='future':loss=F.mse_loss(pred,y[i])
            if method=='feedback':loss=F.mse_loss(pred,u[i])
            if method in ('rank','shuffle'):
                s=u[perm[i] if method=='shuffle' else i]
                truth=s[:B//2]-s[B//2:];gap=pred[:B//2]-pred[B//2:]
                loss=(truth.abs()*F.softplus(-truth.sign()*gap)).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters())+list(h.parameters()),2.)
        opt.step();sched.step()
        if method=='latent':
            with torch.no_grad():
                for t,p in zip(target.parameters(),model.parameters()):t.lerp_(p,.01)
        if step==0 or (step+1)%100==0:
            metrics.append([method,seed,step+1,float(loss.detach()),float(z.detach().std(0).mean())])
    model.eval();model.requires_grad_(False)
    with torch.no_grad():
        code=torch.cat([model(a) for a in x.split(512)]).cpu().numpy()
        noforce=x.clone();noforce[:,:2]=0
        nopos=x.clone();nopos[:,2:4]=0
        F0=torch.cat([model(a) for a in noforce.split(512)]).cpu().numpy()
        P0=torch.cat([model(a) for a in nopos.split(512)]).cpu().numpy()
    assert np.isfinite(code).all() and code.shape==(4352,8)
    torch.save(model.cpu().state_dict(),'checkpoints/'+method+'_'+str(seed)+'.pt')
    print(method,seed,'sec',round(time.perf_counter()-start,2),'std',code.std(0).round(4),flush=True)
    return code,F0,P0,metrics
def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    print(torch.__version__,torch.cuda.get_device_name(),np.__version__,STEPS,B,SEEDS)
    device='cuda'
    with np.load('data/experience.npz')as f:
        x,y,u=[torch.as_tensor(f[k],device=device)for k in ['x','y','u']]
    x,a,s=normalize(x)
    x=x.transpose(1,2).contiguous()
    y=(y-y.mean((0,2),keepdim=True))/y.std((0,2),keepdim=True).clamp_min(1e-6)
    y=y.flatten(1)
    u=(u-u.mean(0))/u.std(0)
    codes={};abl={};rows=[]
    for seed in SEEDS:
        torch.manual_seed(seed+1234)
        idx=torch.randint(N,(STEPS,B),device=device)
        pos=torch.randint(121,(STEPS,B,1,1),device=device)
        axis=torch.arange(160,device=device)[None,None,None,:]
        mask=(axis>=pos)&(axis<pos+40)
        perm=torch.randperm(N,device=device)
        for method in METHODS:
            key=method+'_'+str(seed)
            z,f0,p0,m=fit(method,seed,x,y,u,idx,mask,perm,device)
            codes[key]=z;abl[key+'_nf']=f0;abl[key+'_np']=p0;rows.extend(m)
    np.savez('results/codes.npz',**codes);np.savez('results/ablations.npz',**abl)
    np.savez('results/scales.npz',mean=a.cpu().numpy(),std=s.cpu().numpy())
    with open('results/train.csv','x',newline='')as f:
        w=csv.writer(f);w.writerow(['method','seed','step','loss','std']);w.writerows(rows)
    print('FROZEN',hashlib.sha256(Path('results/codes.npz').read_bytes()).hexdigest())
if __name__=='__main__':main()
