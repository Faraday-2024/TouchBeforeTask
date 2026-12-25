"""Matched control on 08F discovery split. Selected after viewing the original scores."""
from holdout import *
from audit import svd,check
def main():
    w,_=data()
    u=np.stack([np.linalg.norm(w[:,:,i:i+3],axis=2).max(1)for i in [0,3]],1)
    with np.load('results/codes.npz')as z,np.load('results/ctrl_codes.npz')as ctrl:
        source={k:v.astype('d')for f in [z,ctrl]for k,v in f.items()}
    existing={(int(r['fold']),int(r['first']),r['method'],int(r['seed']),r['task']):float(r['stop']) for r in read('results/choices.csv')if float(r['price'])==.05}
    records=[]
    for g,tr,te,r,q in paired():
        f=g['fold']
        x=w[np.r_[tr.ravel(),te.ravel()],:64]
        controls=simple(x,x[:192].mean((0,1)),x[:192].std((0,1)).clip(1e-8))
        gap=u[r[:,0]]-u[r[:,1]]
        unit=abs(gap).mean(0)
        truth=(u[q[:,0]]-u[q[:,1]])/unit
        for method in ['future','rank','rank_shuf','energy','stats','blank','recon']:
            for seed in [0]if method in controls else SEEDS:
                z=controls[method]if seed==0 else source[f'{f}.{method}.{seed}']
                for first in [0,1]:
                    a=z[first::2]
                    pred=svd(a[:96],gap,a[96:])
                    err=penalty(truth,pred).mean(0)
                    for j,t in enumerate(['first3','last3']):
                        if method not in ['rank_shuf','energy']:check(err[j],existing[(f,first,method,seed,t)])
                        records.append(dict(**g,method=method,seed=seed,first=first,task=t,cost=err[j]))
    save('results/comparison.csv',records)
    for r in aggregate(records,['method','task'],['cost']):print(r['method'],r['task'],round(r['cost'],5))
if __name__=='__main__':main()
