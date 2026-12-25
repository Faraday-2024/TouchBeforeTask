from train import Encoder,torch,Path,np
from commit2 import signals,fit_small,posterior,net,select,price
def run():
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    base=Path('../08a_sensory')
    pars=np.load(base/'results/scales.npz')
    cmd,_=signals()
    demo=np.load('data/demo.npy')
    x=torch.tensor(np.load('reuse/intervention.npy'),device='cuda').view(-1,160,6)
    x=((x-torch.tensor(pars['mean'],device='cuda'))/torch.tensor(pars['std'],device='cuda')).transpose(1,2).contiguous()
    initial=np.load('reuse/initial.npz')
    params=dict(np.load('reuse/actors.npz'));coeff=np.load('reuse/calibration.npy')
    locks=np.load('reuse/decisions.npz')
    out={};codes={}
    for k in initial.files:
        model=Encoder()
        model.load_state_dict(torch.load(base/'checkpoints'/(k+'.pt'),weights_only=True,map_location='cpu'))
        model=model.cuda().eval()
        with torch.no_grad():
            vec=torch.cat([model(b)for b in x.split(512)]).cpu().numpy().reshape(2,2048,2,8)
        codes[k]=vec
        original,b,c,m,s=fit_small(initial[k],demo)
        i=list(params['names']).index(k+'__full')
        p={j:v[i]for j,v in params.items()if j!='names'}
        options=[]
        for r in (original,(vec[0]-m)/s,(vec[1]-m)/s):
            inp,_=posterior(r,cmd,b,c)
            options.append(select(net(p,inp),coeff[i,2,0],price[2]))
        assert np.array_equal(locks['replay__'+k][2],options[0])
        out[k]=np.asarray(options,dtype='u1')
    np.savez('reuse/perturbed.npz',**codes)
    np.savez('reuse/intervene.npz',**out)
    print(torch.cuda.get_device_name(),'matched original picks for',len(out),'seeds')
if __name__=='__main__':run()
