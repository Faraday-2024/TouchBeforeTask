from train import *
def extra(method,seed,x,y,idx,perm):
    torch.manual_seed(seed)
    model=Encoder().cuda();h=head(960 if method=='sensory' else 1920).cuda()
    opt=torch.optim.AdamW(list(model.parameters())+list(h.parameters()),lr=.0015,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00008)
    for i in idx:
        z=model(x[i])
        if method=='sensory':
            pred=h(z).view(B,6,160)
            loss=F.mse_loss(pred[:,:4],x[i,:4])
        else:
            pred=h(z).view(B,3,160,4)
            target=y[perm[i] if method=='mixedup' else i]
            if method=='horizontal':loss=F.mse_loss(pred[:,0],target[:,0])
            elif method=='vertical':loss=F.mse_loss(pred[:,1:],target[:,1:])
            else:loss=F.mse_loss(pred,target)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters())+list(h.parameters()),2.)
        opt.step();sch.step()
    print(method,seed,float(loss.detach()),flush=True)
    torch.save(model.cpu().state_dict(),'checkpoints/'+method+'_'+str(seed)+'.pt')
    return model.cuda().eval()
def readcode(m,x):
    with torch.no_grad():return torch.cat([m(v)for v in x.split(512)]).cpu().numpy()
def more():
    assert torch.cuda.is_available()
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with np.load('data/experience.npz')as f:x,y=[torch.tensor(f[k],device='cuda') for k in ['x','y']]
    x,a,s=normalize(x);x=x.transpose(1,2).contiguous()
    v=torch.tensor(np.load('data/new_x.npy'),device='cuda').view(-1,160,6)
    v=((v-a)/s).transpose(1,2).contiguous()
    y=(y-y.mean((0,2),keepdim=True))/y.std((0,2),keepdim=True).clamp_min(1.e-6)
    original=np.load('results/codes.npz')
    codes={};check=[]
    for seed in SEEDS:
        torch.manual_seed(seed+1234)
        idx=torch.randint(N,(STEPS,B),device='cuda')
        pos=torch.randint(121,(STEPS,B,1,1),device='cuda')
        perm=torch.randperm(N,device='cuda')
        for name in METHODS+['horizontal','vertical','mixedup','sensory']:
            key=name+'_'+str(seed)
            if name in METHODS:
                m=Encoder();m.load_state_dict(torch.load('checkpoints/'+key+'.pt',map_location='cpu',weights_only=True));m=m.cuda().eval()
                diff=np.abs(readcode(m,x)-original[key]).max()
                check.append(float(diff));assert diff<1.e-5
            else:
                m=extra(name,seed,x,y,idx,perm)
                codes[key+'_old']=readcode(m,x)
            codes[key]=readcode(m,v).reshape(768,2,8)
    print('21 checkpoint matches max difference',max(check))
    np.savez('results/fresh.npz',**codes)
if __name__=='__main__':more()
