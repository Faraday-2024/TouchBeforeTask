"""CPU check of trained states. Perturb only the 26 evaluation traces, keeping 4 anchors fixed."""
import torch
import learn
from readout import *
def main():
    learn.DEVICE='cpu';torch.set_num_threads(2)
    _,a,y,t=meta()
    target,carry,_,_=sensors()
    raw=load()
    checks=[];effects=[]
    rng=np.random.default_rng(4817)
    with np.load('results/codes.npz') as codes,np.load('results/heads.npz')as heads:
        for g,s,q in groups(a,y,t):
            if g['case']!='new':continue
            f=g['fold']
            u=raw[q,:80,:].copy()
            shuf=np.take_along_axis(u[:,16:],rng.random((30,64)).argsort(1)[:,:,None],axis=1)
            flat=np.repeat(u[:,16:].mean(1,keepdims=True),64,axis=1)
            cases={k:torch.tensor(pack(v)/64.)for k,v in [('orig',u[:,16:]),('shuf',shuf),('flat',flat)]}
            cases['static']=torch.tensor(pack(u[:,:16].mean(1,keepdims=True)).repeat(64,1)/64.)
            cases['spatial']=torch.tensor(u[:,16:]/64.)
            cond=torch.tensor([[1.,0.]]).repeat(30,1)
            states=torch.load(f'results/state{f}.pt',map_location='cpu',weights_only=True)
            for m in MODELS:
                for seed in SEEDS:
                    key=datakey(f,m,seed)
                    state=states[key]
                    net=learn.Encode(m=='spatial').eval()
                    net.load_state_dict(state['enc'])
                    head=learn.head(1 if m=='rank' else 8).eval()
                    head.load_state_dict(state['dec'])
                    z=codes[key].astype('d')
                    inp=cases[m if m in ['static','spatial'] else 'orig']
                    with torch.inference_mode():
                        now=net(inp)
                        rel=np.linalg.norm(z[q]-now.numpy())/max(np.linalg.norm(z[q]),1e-8)
                        dif=0.
                        if m in FORECAST:
                            out=head(torch.cat([now,cond],1))*state['sd']+state['mu']
                            truth=heads[key][q]
                            dif=np.linalg.norm(truth-out.numpy())/max(np.linalg.norm(truth),1e-8)
                    assert max(rel,dif)<.002,(f,m,seed,rel,dif)
                    checks.append(dict(fold=f,method=m,seed=seed,code=rel,head=dif))
                    if m not in ['absolute','residual','res_shuf','recon','latent','random']:continue
                    for variant in ['orig','shuf','flat']:
                        v=z.copy()
                        if variant!='orig':
                            with torch.inference_mode():v[q[4:]]=net(cases[variant][4:]).numpy()
                        assert np.array_equal(z[q[:4]],v[q[:4]]) and np.array_equal(z[s],v[s])
                        p=predict(v,target,s,q)
                        y0=target[q]
                        pred,w=calibrated(p,y0[:4])['trust4']
                        loss=np.mean((y0[4:]-pred)**2,axis=0)/scales(y0)
                        for j,task in enumerate(NAMES):
                            effects.append(dict(**g,method=m,seed=seed,task=task,variant=variant,norm=loss[j],weight=w[j]))
            print('checked',f,flush=True)
    write('results/reload.csv',checks);write('results/effects.csv',effects)
    print('max code / head',max(r['code'] for r in checks),max(r['head']for r in checks))
    print('verified',len(checks),len(effects))
if __name__=='__main__':main()
