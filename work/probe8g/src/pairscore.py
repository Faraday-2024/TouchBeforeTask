"""Post-freeze paired tests. Pass no condition IDs into the one-probe readout."""
from core import *
from double import splits2,METHODS2
CONTROLS=['energy','pose_energy','blank']
WITH=[(m,s) for m in METHODS2 for s in SEEDS]+[(m,0)for m in CONTROLS]
def centered(x):
    avg=x.reshape(3,24,-1).mean(0)
    return x-np.tile(avg,(3,1)),np.tile(avg,(2,1))
def readout(z,d):
    base=lin(z[:72],d,1)
    scores=base(z[72:])
    x,xbar=centered(z[:72]);y,ybar=centered(d)
    add=lin(x,y,1)(z[72:]-xbar)
    return scores,ybar,ybar+add
def values(true,p,table,adjusted):
    x=true.reshape(2,24);v=p.reshape(2,24)
    c=penalty(x,v);s=penalty(x,v[::-1])
    change=x[0]*x[1]<0
    gap=x[0]-x[1];pred=v[0]-v[1]
    return dict(cost=c.mean(),swapped=s.mean(),swap_gain=s.mean()-c.mean(),
        flip=change.mean(),flip_total=(c*change).mean(),flip_swapped_total=(s*change).mean(),
        magnitude=abs(gap).mean(),order_num=penalty(gap,pred).mean(),order_den=(gap!=0).mean(),
        order_correct=((gap*pred>0)+.5*((gap!=0)&(pred==0))).mean(),
        table=penalty(true,table).mean(),augmented=penalty(true,adjusted).mean(),
        table_mse=np.mean((table-true)**2),mse=np.mean((adjusted-true)**2))
def divide(rows):
    for r in rows:
        for k,num,den in [('order_error','order_num','magnitude'),('order_acc','order_correct','order_den'),
                          ('mse_ratio','mse','table_mse'),('flip_cost','flip_total','flip'),('flip_swap','flip_swapped_total','flip')]:
            r[k]=r[num]/r[den] if r[den]>0 else np.nan
    return rows
def main():
    w=data()[0];pose=load('data/pose.npz')['pose'];peak=peaks(w)
    frozen=load('results/pair_codes.npz');assert len(frozen)==960
    raw=[];index=[];output=[]
    for g,tr,te,r,q in splits2():
        f=g['fold'];ids=np.r_[tr.ravel(),te.ravel()];assert np.array_equal(frozen[f'idx_{f}'],ids)
        simple=dict(energy=energy(w[ids,:64],144),pose_energy=energy(pose[ids],144),blank=np.zeros((240,8)))
        d=gap(peak,r);unit=abs(d).mean(0);assert min(unit)>0
        y=gap(peak,q)/unit
        for m,sd in WITH:
            z=(simple[m] if sd==0 else frozen[f'{f}.{m}.{sd}']).astype('d')
            assert np.isfinite(z).all()and z.shape==(240,8)
            for first in (0,1):
                p,tab,aug=[v/unit for v in readout(z[first::2],d)]
                if m=='blank':equal(aug,tab)
                index.append(dict(**g,method=m,seed=sd,first=first));output.append(np.stack([y,p,tab,aug],-1))
                for j,t in enumerate(TASKS):
                    measures=values(y[:,j],p[:,j],tab[:,j],aug[:,j])
                    raw.append(dict(**index[-1],task=t,**measures))
    assert len(index)==2160 and len(raw)==4320
    save('results/pairs_index.csv',index)
    np.savez_compressed('results/pairs_predictions.npz',data=np.stack(output))
    save('results/pairs_detail.csv',raw)
    fields=list(measures)
    by=divide(aggregate(raw,['pair','left','right','method','task'],fields))
    save('results/pairs_by_surface.csv',by)
    # Within each pair first pool the error numerators and denominators over motion/seed.
    # Then average pairwise ratios over the ten pairs.
    final=aggregate(by,['method','task'],fields+['order_error','order_acc','mse_ratio','flip_cost','flip_swap'])
    for r in final:
        r['pooled_mse_ratio']=r['mse']/r['table_mse']
        r['pooled_order_error']=r['order_num']/r['magnitude']
        r['pooled_flip_cost']=r['flip_total']/r['flip']
        r['pooled_flip_swap']=r['flip_swapped_total']/r['flip']
        print(r['task'],r['method'],*[round(r[k],6)for k in ['cost','swapped','order_error','order_acc','table','augmented','mse_ratio']])
    save('results/pairs_summary.csv',final)
    seeds=divide(aggregate(raw,['pair','seed','method','task'],fields))
    save('results/pairs_seed.csv',aggregate(seeds,['seed','method','task'],fields+['order_error','order_acc','mse_ratio']))
    stats=[]
    lookup={(r['task'],r['method'],r['pair']):r for r in by}
    for t in TASKS:
        selected=[lookup[t,'cross',i]for i in range(10)]
        for control in ['cell','pose','cross_break','energy','pose_energy','swapped','table','mse_ratio','order_error','rank','blank']:
            delta=[]
            for i,r in enumerate(selected):
                if control=='swapped':v=r['swap_gain']
                elif control=='table':v=r['table']-r['augmented']
                elif control=='mse_ratio':v=1-r['mse_ratio']
                elif control=='order_error':v=.5-r['order_error']
                else:v=lookup[t,control,i]['cost']-r['cost']
                delta.append(v)
            wins=int(sum(i>1e-12 for i in delta))
            req=0 if control=='order_error'else 8
            stats.append(dict(task=t,control=control,gain=np.mean(delta),wins=wins,required=req,
                 included=int(control not in ['rank','blank']),passed=int(np.mean(delta)>0 and wins>=req),
                 worst=min(delta),best=max(delta)))
    save('results/pairs_checks.csv',stats)
if __name__=='__main__':main()
