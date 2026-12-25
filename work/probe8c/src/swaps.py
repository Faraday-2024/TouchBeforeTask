"""Post hoc paired sensor interventions. Only the choice of a paid action can change."""
from shared import *
from scores2 import writefile
def main():
    verify('reuse/swapcode.sha256')
    steps=np.load('reuse/intervene.npz');p=np.load('reuse/branches.npz')
    demo=np.load('data/demo.npy');truth=np.load('reuse/held.npy')
    table=[];dist=[];results=[]
    for t,task in enumerate(('sweep','pulse')):
        mat=np.random.default_rng(894991+t).multinomial(B,np.ones(B)/B,10000)/B
        sample=[]
        for k in steps.files:
            costless=losses(p[k],truth,demo)[:,t]
            act=steps[k][:,:,t]
            a=np.arange(B)[None,:]
            reg=costless[a,act]
            vals=np.stack([reg+.04*count[act],reg,count[act],act!=act[0],(act>0)!=(act[0]>0)],axis=2)
            sample.append(vals)
            for j,lab in enumerate(['original','noise','other']):
                d=vals[j].mean(0)
                dist.append(dict(task=task,seed=k,intervention=lab,total=d[0],contact=d[2],changed=d[3],changedStop=d[4]))
        avg=np.mean(sample,axis=0)
        for i,lab in enumerate(['original','noise','other']):
            p0=avg[i].mean(0)
            table.append(dict(task=task,intervention=lab,total=p0[0],regret=p0[1],contacts=p0[2],changed=p0[3],changedStop=p0[4]))
        for j,k in [(1,0),(2,0),(2,1)]:
            gap=avg[j]-avg[k]
            ci=np.quantile(mat@gap,[.025,.975],axis=0)
            for o,title in enumerate(['loss','regret','contacts','changed','changedStop']):
                results.append(dict(task=task,comp=['original','noise','other'][j],base=['original','noise','other'][k],metric=title,delta=gap[:,o].mean(),low=ci[0,o],high=ci[1,o]))
    writefile('swaps',table);writefile('swap_seeds',dist);writefile('swap_pairs',results)
    for f in table:print(f)
    for f in results:
        if f['comp']=='other' and f['base']=='noise':print(f)
if __name__=='__main__':main()
