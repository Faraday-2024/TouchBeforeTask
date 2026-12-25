"""Reload the 630 saved CPU model states and verify both source & exterior codes."""
from train import *
torch.set_num_threads(2)
w,_=data();checks=[]
with np.load('results/codes.npz')as z:
    for g,tr,te,_,_ in paired():
        f=g['fold'];idx=np.r_[tr.flatten(),te.flatten()]
        d=torch.load(f'results/state{f}.pt',map_location='cpu',weights_only=True)
        mu=w[tr.flatten(),:64].mean((0,1));sd=w[tr.flatten(),:64].std((0,1)).clip(1e-8)
        np.testing.assert_allclose(mu,d['mean'].numpy());np.testing.assert_allclose(sd,d['scale'].numpy())
        x=torch.tensor(((w[idx,:64]-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32)
        for m,seed in itertools.product(MODELS,SEEDS):
            k=f'{f}.{m}.{seed}'
            mod=Encoder().eval();mod.load_state_dict(d[k]['enc'])
            with torch.inference_mode():a=mod(x).numpy()
            b=z[k];rel=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-8)
            assert rel<.002,(k,rel)
            checks.append(dict(fold=f,method=m,seed=seed,relative=rel))
print('verified',len(checks),'max relative',max(r['relative']for r in checks))
save('results/reload.csv',checks)
