from intervene import *
def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    x=torch.tensor(np.load('data/experience.npz')['x'][:N],device='cuda')
    x,a,s=normalize(x);x=x.transpose(1,2).contiguous()
    v=torch.tensor(np.load('data/new_x.npy'),device='cuda').view(-1,160,6)
    v=((v-a)/s).transpose(1,2).contiguous()
    codes={}
    print(torch.cuda.get_device_name(),torch.__version__)
    with np.load('data/repeat.npz')as data:
        for method in ['exact','canonical','vary']:
            y=torch.tensor(data[method],device='cuda')
            y=(y-y.mean((0,2),keepdim=True))/y.std((0,2),keepdim=True).clamp_min(1.e-6)
            for seed in SEEDS:
                torch.manual_seed(seed+1234)
                idx=torch.randint(N,(STEPS,B),device='cuda')
                m=extra(method,seed,x,y,idx,None)
                key=method+'_'+str(seed)
                codes[key+'_old']=readcode(m,x)
                codes[key]=readcode(m,v).reshape(768,2,8)
    np.savez('results/repeated.npz',**codes)
if __name__=='__main__':main()
