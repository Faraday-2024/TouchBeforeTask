"""Event-aligned curves. Uses logged decisions on three replayed variants."""
import numpy as np
from active import save,bank
from belief import Model6,MISS
from exact import Exact
from online import AgentBatch
from experiment import World,T
from extra import phases
from intervene import SEED,REPS
from analyze import read,col,subset

def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale)
    w=World(te,m,scale,REPS,SEED)
    w.set_scene('mix')
    phase=phases(w)
    starts=(phase==3)&np.vstack([np.ones(w.n,bool),phase[:-1]!=3])
    u,v=np.where(starts)
    rows=read('intervention')
    eligible=(u+149<T)
    u,v=u[eligible],v[eligible]
    t=u[:,None]+np.arange(150)
    use=(phase[t,v[:,None]]==3).all(1)
    u,v=u[use],v[use]
    axis=np.arange(-40,150)
    time=u[:,None]+axis
    assert np.all(time>=0)
    assert (phase[time[:,:40],v[:,None]]==1).all()
    out=[]
    windows=[]
    for method in ['four','passive','same_random','rare']:
        x=Exact(m)
        if method=='rare':
            from online import Rare
            x=Rare(m)
        a=AgentBatch(x,w.n,0 if method=='passive' else 2.)
        idx=np.arange(w.n)
        arr=np.zeros((T,w.n,3))
        for j in range(T):
            arr[j,:,0]=a.b[:,0]
            arr[j,:,1]=a.b.argmax(1)==0
            act=a.request(w.obs[j,:,:,0])
            sensed=np.where(act==0,MISS,w.read[j,idx,(act>2).astype(int),(act-1)%2])
            pick=a.select(sensed)
            audit=a.review()
            if method=='same_random':
                audit=np.where(schedule[j],np.where(a.c<4,w.which[j],a.best),-1)
            arr[j,:,2]=audit>=0
            extra=np.where(audit<0,MISS,w.read[j,idx,pick,audit])
            a.observe(audit,extra,w.feedback[j,idx,pick])
        if method=='four': schedule=arr[:,:,2].astype(bool)
        sub=arr[time,v[:,None]]
        hit=np.lib.stride_tricks.sliding_window_view(sub[:,40:,1],10,axis=1).all(-1)
        delay=np.where(hit.any(1),10+hit.argmax(1),151)
        old=subset(rows,scene='mix',method=method)
        assert col(old,'eligible').sum()==len(delay)
        np.testing.assert_array_equal(np.bincount(v[delay<=150],minlength=w.n),col(old,'recovered'))
        np.testing.assert_array_equal(arr[:,:,2].sum(0),col(old,'audits'))
        for i,rep in enumerate(v):
            windows.append(dict(method=method,rep=rep,start=u[i],sensor=w.state[u[i]-1,rep],
                   delay_capped=delay[i],paid_150=int(sub[i,40:,2].sum())))
        for j,tick in enumerate(axis):
            p,h,pay=sub[:,j].mean(0)
            out.append(dict(method=method,step=tick+1,windows=len(delay),p_healthy=p,healthy=h,paid=pay,
                     ten_in_row=(delay<=tick+1).mean()))
    save('curves.csv',out)
    save('windows.csv',windows)
    print('Complete recovery windows',len(v))

if __name__=='__main__':
    main()
