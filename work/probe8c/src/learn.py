"""Policy fitting on source data alone. No target-task demonstrations or outcomes are available."""
import torch,torch.nn as nn
from shared import *
def data():
    feedback=np.load('data/source.npz')
    demo=feedback['demo'];outcome=feedback['y']
    cmd,amp=directions()
    initial=load('seen');extra=load('trainmore')
    xs=[];ys=[];vals=[];schedule=[]
    for k,mode in policy_list(initial):
        z,b,center,m,s=fit(initial[k],demo)
        z=z[:S]
        future=((extra[k]-m)/s).reshape(S,2,3,8)
        d=decisions(z,future,b,center)
        loss=losses(d,outcome,demo)
        x,gap=posterior(z,cmd[:S],b,center,mode)
        y=loss[:L,:,:1]-loss[:L,:,1:]
        if mode=='permute':
            y=y[np.random.default_rng(8911+int(k.split('_')[-1])).permutation(L)]
        xs.append(x[:,:L].reshape(-1,x.shape[-1]))
        ys.append(np.stack([y,y[...,perm]]).reshape(-1,7).astype('f'))
        vals.append((x[:,L:],gap[L:],loss[L:]))
        schedule.append(k+'__'+mode)
    return np.stack(xs),np.stack(ys),schedule,vals,amp[L:S]
def optimize(x,y):
    # Independent networks in parallel. No parameter sharing or cross-network normalization.
    torch.manual_seed(893363)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    print(torch.cuda.get_device_name(),x.shape,y.shape)
    device='cuda';nm,ns,dim=x.shape
    x=torch.as_tensor(x,device=device);y=torch.as_tensor(y,device=device)
    mu=x.mean(1,keepdim=True);sd=x.std(1,keepdim=True).clamp_min(.001)
    x=((x-mu)/sd).clamp(-8,8)
    W=[];b=[]
    for a,o in ((dim,64),(64,64),(64,7)):
        W.append(nn.Parameter(torch.randn(nm,a,o,device=device)*(1.25/a**.5)))
        b.append(nn.Parameter(torch.zeros(nm,1,o,device=device)))
    opt=torch.optim.AdamW(W+b,lr=.0025,weight_decay=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1400,eta_min=.0001)
    for i in range(1400):
        ii=torch.randint(ns,(256,),device=device)
        h=x[:,ii]
        for j in range(3):
            h=torch.bmm(h,W[j])+b[j]
            if j<2:h=nn.functional.silu(h)
        loss=((h-y[:,ii])**2).mean((1,2))
        opt.zero_grad(set_to_none=True);loss.sum().backward();opt.step();sch.step()
        if i%200==0 or i==1399:print('step',i+1,'mean loss',float(loss.mean().detach()),flush=True)
    params={'mu':mu,'std':sd}
    for j in range(3):params['w'+str(j)]=W[j];params['b'+str(j)]=b[j]
    return {k:r.detach().cpu().numpy()for k,r in params.items()}
def run():
    x,y,names,valid,amp=data()
    p=optimize(x,y)
    np.savez('results/actors.npz',names=np.array(names),**p)
    # Calibrate on source tasks only. Run simple alternatives once per full pathway.
    np.savez('results/validation.npz',amp=amp,x=np.stack([v[0]for v in valid]),gap=np.stack([v[1]for v in valid]),loss=np.stack([v[2]for v in valid]))
    print('policies frozen',len(names))
if __name__=='__main__':run()
