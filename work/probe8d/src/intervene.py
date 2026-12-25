"""Frozen, query-only perturbations. The source and opposite-action gallery are unchanged."""
import train
from common import *
from score import evaluate
import torch
def main():
    torch.set_num_threads(2)
    rows,y,a,c=meta()
    target=outcome()
    methods=['future','recon','shuffle','delta','delta_shuffle','random']
    result=[];checks=[]
    x=loadx()
    order=np.random.default_rng(3805).random((300,64)).argsort(1)
    with np.load('results/memory.npz',allow_pickle=False)as mem:
        for f,s,t,tr,te in split(y,a,c):
            if len({rows[i]['date']for i in te if a[i]==1})!=1:continue
            print('fold',f,s,t,flush=True)
            keep=mem[f'keep_{f}']
            sig=np.arcsinh(x[te,:80][:,:,keep].transpose(0,2,1).copy()/10.)
            b=sig[:,:,:16].mean(2,keepdims=True)
            h=sig[:,:,16:]
            variants=dict(original=h,permute=np.take_along_axis(h,order[te,None,:],2),
                          mean=h.mean(2,keepdims=True).repeat(64,axis=2),
                          baseline=b.repeat(64,axis=2))
            weights=torch.load(f'results/fold{f}.pt',map_location='cpu',weights_only=True)
            net=train.Encoder(len(keep)).eval()
            for method in methods:
                for sd in seeds:
                    name=f'{method}_{f}_{sd}'
                    net.load_state_dict(weights[name])
                    clean=mem[name]
                    for v,obs in variants.items():
                        inp=obs-b if method.startswith('delta')else obs
                        with torch.inference_mode():z=net(torch.from_numpy(inp.copy())).numpy()
                        orig=clean[te]
                        frac=np.linalg.norm(orig-z)/max(np.linalg.norm(orig),1e-8)
                        if v=='original':
                            checks.append(dict(fold=f,method=method,seed=sd,relative=frac))
                            assert frac<.0005,(f,method,sd,frac)
                            z=orig
                        for k in [0,1]:
                            pert=clean.copy()
                            pert[te[a[te]==k]]=z[a[te]==k]
                            assert np.array_equal(pert[tr],clean[tr])
                            assert np.array_equal(pert[a!=k],clean[a!=k])
                            result.append(dict(fold=f,left=s,right=t,method=method,seed=sd,variant=v,action=k,
                                               **evaluate(pert,target,tr,te,y,a,k)))
    assert len(result)==576 and len(checks)==72
    savecsv('results/intervene.csv',result)
    savecsv('results/reload.csv',checks)
    print('max relative error',max(r['relative'] for r in checks))
    for method in methods:
        for v in variants:
            r=[x for x in result if x['method']==method and x['variant']==v]
            print(method,v,round(np.mean([x['acc']for x in r]),5),round(np.mean([x['norm']for x in r]),5))
if __name__=='__main__':main()
