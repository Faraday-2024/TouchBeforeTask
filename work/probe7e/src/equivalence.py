"""After looking at the main results, check when an estimate could affect a decision."""
from experiment7e import *
from scoring7e import levels
def policy(tab,k,b,positive):
    m=tab.lib.m
    pairs=[]
    for i,j in np.ndindex(4,4):
        a=int(tab.acts[k,b,i,j])
        if not a:
            bins=[MISS]
        elif positive:
            bins=np.flatnonzero(m.pk[(a-1)%2,(j if a>2 else i)]>0)
        else:bins=np.arange(8)
        pairs.append((a,*map(int,tab.pick[k,b,i,j,bins])))
    return tuple(pairs)

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    different=np.zeros((2,101,4,4),bool)
    rows=[]
    groups=[]
    for k in range(2):
        for supported in [False,True]:
            label='support' if supported else 'all'
            full=policy(tab,k,100,supported)
            seen={}
            last=None
            for b in range(101):
                sig=policy(tab,k,b,supported)
                class_id=seen.setdefault(sig,len(seen)+1)
                mask=np.array([u!=v for u,v in zip(sig,full)]).reshape(4,4)
                if not supported:different[k,b]=mask
                target=sum(z[0]!=0 and (z[0]-1)%2==k for z in sig)
                rows.append(dict(channel=k,bins=label,tick=b,group=class_id,target_pairs=target,
                                 distinct_pairs=mask.sum(),same_full=int(not mask.any())))
                if last!=sig:
                    groups.append(dict(channel=k,bins=label,first=b,last=b,group=class_id,
                        target_pairs=target,distinct_pairs=mask.sum(),same_full=int(not mask.any())))
                else:groups[-1]['last']=b
                last=sig
    save('tables',rows)
    save('ranges',groups)
    out=[]
    w=World(te,lib.m,scale,48,786143)
    for case in levels(35,65,85):
        start,k,r,length=environment(w,lib.m,case)
        x=w.obs[...,0]
        h,s=interact(tab,x,w.read,w.feedback,['value'])
        weight=np.rint(s[:,:,k,0]*100).astype(int)
        event=r>0
        entered=(h[:,0,:,4]==k)&event
        distinct=different[k].any((1,2))[weight]&event
        pair=different[k,weight,x[:,:,0],x[:,:,1]]&event
        assert np.all(pair<=distinct) and np.all(event.sum(0)==length)
        for j in range(w.n):
            out.append(dict(case=case,rep=j,steps=event[:,j].sum(),
                can_differ=distinct[:,j].sum(),pair_diff=pair[:,j].sum(),
                active=entered[:,j].sum(),active_can=(entered[:,j]&distinct[:,j]).sum(),
                active_pair=(entered[:,j]&pair[:,j]).sum()))
        print(stamp(),case,'opportunities counted',flush=True)
    save('opportunities',out)
if __name__=='__main__':execute('equivalence',main)
