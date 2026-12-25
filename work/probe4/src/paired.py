"""Hold the scoring trials and decision policy fixed, vary the purchased measurement alone."""
from replay import *

def locked(t,tr):
    a=t[tr].mean(1)
    future=(np.roll(t,-3,axis=1)+np.roll(t,-4,axis=1))/2
    d=((future*future).sum(2,keepdims=True)+(a*a).sum(1)-2*future@a.T)/t.shape[-1]
    u=d[tr]
    return d/(np.abs(u[:,None]-u[None,:]).mean()/2)

def main(cache):
    rr=[]
    for robot in ['Baxter','UR5']:
        obj,color,c,w,raw=load(cache,robot)
        for g in range(3):
            tr=(c+w)%3!=g
            i,j=np.triu_indices(90,1)
            good=(~tr[i])&(~tr[j])&(color[i]==color[j])
            ix=i[good],j[good]
            a=[np.concatenate([scale(raw[act,mode],tr) for mode in MODES],axis=2)
                         for act in ['pick','push','shake']]
            m=code(a[2],tr)
            labels=[cluster(v,tr,4,169+h) for h,v in enumerate(a)]
            for task in TASKS:
                y=locked(scale(raw[task],tr),tr)
                for fit in [1,2]:
                    baseline=None
                    for observed in [1,2]:
                        off=np.where(tr,fit,observed)
                        sensors=[z[np.arange(90)[:,None],(np.arange(5)[None,:]+off[:,None])%5] for z in labels]
                        d=score(m,sensors,tr,y,4,ix,dict(robot=robot,fold=g,task=task[0],fit=fit,observed=observed))
                        no,active=d[0],d[4]
                        assert active['method']=='active'
                        fixed=[no['total'],active['pick'],active['push'],active['repeat']]
                        if baseline is None:
                            baseline=fixed
                        assert np.array_equal(baseline,fixed)
                        rr.append(dict(robot=robot,fold=g,task=task[0],fit=fit,observed=observed,
                           stop=no['total'],active=active['total'],saving=no['total']-active['total'],
                           fee=active['fee'],gross=no['total']-active['regret']))
    save('robot_paired.csv',rr)
    for robot in ['Baxter','UR5']:
        for t in ['hold','drop']:
            for fit in [1,2]:
                sub=[x for x in rr if x['robot']==robot and x['task']==t and x['fit']==fit]
                print(robot,t,'fit',fit,'avg net savings',*[round(np.mean([z['saving'] for z in sub if z['observed']==k]),5) for k in [1,2]])

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'cache'))
