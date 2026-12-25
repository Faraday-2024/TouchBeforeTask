"""Separate theoretical lookup changes from changes on readings actually observed."""
from experiment7e import *
from scoring7e import levels,read
from equivalence import policy
import io
def main():
    original={(r['case'],int(r['rep'])):r for r in read('opportunities')}
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,48,786143)
    out=[]
    for case in levels(35,65,85):
        _,k,r,_=environment(w,lib.m,case)
        mem=w.obs[...,0]
        h,s=interact(tab,mem,w.read,w.feedback,['value'])
        act,pick,review,buy,mode,amount=h[:,0].transpose(2,0,1)
        event=r>0
        active=(mode==k)&event
        weight=np.rint(s[:,:,k,0]*100).astype(int)
        i,j=mem.transpose(2,0,1)
        a=tab.acts[k,weight,i,j]
        b=tab.acts[k,100,i,j]
        np.testing.assert_array_equal(b[active],act[active])
        different=active&(a!=b)
        ident=active&(a==b)
        bins=np.full(a.shape,MISS,int)
        t,v=np.nonzero(ident&(b>0))
        slot=(b[t,v]>2).astype(int)
        sensor=(b[t,v]-1)%2
        bins[t,v]=w.read[t,v,slot,sensor]
        off=np.zeros_like(active)
        off[t,v]=lib.m.pk[sensor,mem[t,v,slot],bins[t,v]]==0
        p=tab.pick[k,weight,i,j,bins]
        q=tab.pick[k,100,i,j,bins]
        np.testing.assert_array_equal(q[ident],pick[ident])
        realized=different|(ident&(p!=q))
        base=policy(tab,k,100,True)
        flags=np.array([[u!=v for u,v in zip(policy(tab,k,b,True),base)]
                        for b in range(101)]).reshape(101,4,4)
        support=flags[weight,i,j]
        assert not (realized&~(support|off)).any()
        for seq in range(w.n):
            prev=original[case,seq]
            assert active[:,seq].sum()==int(prev['active'])
            assert realized[:,seq].sum()<=int(prev['active_pair'])
            out.append(dict(case=case,rep=seq,active=prev['active'],all=prev['active_pair'],
                positive=(support[:,seq]&active[:,seq]).sum(),actual=realized[:,seq].sum(),
                new_action=different[:,seq].sum(),off_support=off[:,seq].sum(),
                changed_off_support=(off[:,seq]&realized[:,seq]).sum()))
        print(stamp(),case,'verified.',flush=True)
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=out[0].keys())
    writer.writeheader()
    writer.writerows(out)
    dest=Path('diagnostics/support.csv')
    payload=buf.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert dest.read_bytes()==payload
        print('Matching table:',dest,flush=True)
    else:
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as f:f.write(payload)
if __name__=='__main__':main()
