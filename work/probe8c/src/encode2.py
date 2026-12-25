"""Replay fixed encoders. Targets, object metadata and probe grouping are never opened."""
from train import torch,Encoder,np,Path,N
ROOT=Path('../08a_sensory')
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    print(torch.cuda.get_device_name(),torch.__version__)
    params=np.load(ROOT/'results/scales.npz')
    old=np.load(ROOT/'data/experience.npz')['x'][:N]
    new=np.concatenate([np.load('reuse/'+k+'.npy').reshape(-1,160,6)for k in ('first','paid')])
    x=torch.tensor(np.concatenate([old,new]),device='cuda')
    x=((x-torch.tensor(params['mean'],device='cuda'))/torch.tensor(params['std'],device='cuda')).transpose(1,2).contiguous()
    src=np.load(ROOT/'results/codes.npz')
    extras=[np.load(ROOT/'results'/n) for n in ('fresh.npz','repeated.npz')]
    pairs={}
    errs=[]
    with torch.no_grad():
        for f in sorted((ROOT/'checkpoints').glob('future_*.pt')):
            key=f.stem
            m=Encoder()
            m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
            m=m.cuda().eval()
            z=torch.cat([m(p) for p in x.split(512)]).cpu().numpy()
            check=src[key][:N] if key in src else next(g[key+'_old'][:N]for g in extras if key+'_old' in g)
            diff=float(np.max(abs(z[:N]-check)))
            assert diff<=1.e-5,key
            errs.append(diff)
            pairs[key]=np.concatenate([check,z[N:]])
    print('frozen encoders',len(pairs),'max difference',max(errs),'shape',z.shape)
    assert len(pairs)==3 and z.shape==(18944,8)
    np.savez('reuse/initial.npz',**{k:v[:6656] for k,v in pairs.items()})
    np.savez('reuse/continuation.npz',**{k:v[6656:] for k,v in pairs.items()})
if __name__=='__main__':main()
