"""Supplemental long disconnection and short pulses with ex-post switching prices."""
from trial7g import *
from stats7g import analyze
STRESS=both('long')+both('pulse')
def stress_scene(w,m,name):
    if name not in STRESS:return scene(w,m,name)
    w.set_scene('stable')
    k='sp'.index(name[-1])
    rng=np.random.default_rng(w.seed+782)
    start=rng.integers(512,1024,w.n)
    d=np.arange(T)[:,None]-start
    episode=(d>=0)&(d<1536)
    pulse=(d%64>=32)&(d%64<36)&name.startswith('pulse')
    active=episode&~pulse
    phase=np.where(episode,np.where(pulse,2,1),0)
    expected=1440 if name.startswith('pulse') else 1536
    assert np.all(active.sum(0)==expected)
    mem=w.obs[...,0]
    donor=w.bad[...,k]
    p=m.pk[k]
    c=p.cumsum(-1)
    u=np.clip(1-c[mem,donor]+p[mem,donor]*rng.random(donor.shape),0,1)
    for code in range(4):
        loc=active[...,None]&(mem==code)
        w.read[...,k][loc]=np.minimum(7,np.searchsorted(c[code],u[loc],side='right'))
    np.testing.assert_array_equal(w.read[...,k][phase!=1],w.obs[...,k+1][phase!=1])
    # For scoring, the episode (including short returns) remains a non-reversed period.
    return start,k,episode,False,[start+1536]

def stress():
    assert not Path('results/stress_series.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,N,834817)
    rows=[]
    t=np.arange(T)[:,None]
    for case in STRESS:
        ev=stress_scene(w,lib.m,case)
        h=run(tab,w.obs[...,0],w.read,w.feedback)
        rr=evaluate(w,lib.m,case,ev,h)
        for i,name in enumerate(POL):
            act=h[:,i,:,0]
            paid=(act>0)&((act-1)%2==ev[1])
            normal=paid&(h[:,i,:,7]==0)
            last=np.maximum.accumulate(np.where(paid,t,-1),axis=0)
            prev=np.vstack([np.full(w.n,-1),last[:-1]])
            event=(prev>=0)&(t-prev>64)&normal
            count=event.sum(0)
            during=(event&ev[2]).sum(0)
            for j,x in enumerate(count):
                row=rr[i*w.n+j]
                assert row['policy']==name and row['rep']==j
                row.update(restart=int(x),in_event=int(during[j]),
                   plus08=row['loss']+.08*x/T,plus40=row['loss']+.40*x/T)
        rows+=rr
        print(stamp(),case,'checked',flush=True)
    save('stress_series',rows)
    analyze('stress_')
if __name__=='__main__':execute('stress',stress)

