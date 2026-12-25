"""Replay observations only. No simulator import or access to either alternative outcome."""
import numpy as np
import csv
from active import ROOT,bank,save
from belief import Model6,MISS
from exact import Exact,decide

def main():
    tr,_,_,scale=bank()
    m=Model6(tr,scale)
    x=Exact(m)
    trace=np.load(ROOT/'trace.npy')
    with open(ROOT/'locked.csv') as f:
        hz={row['method']:float(row['param']) for row in csv.DictReader(f)}
    t0,n,_=trace.shape
    b=np.tile(x.prior,(n,1))
    changes=[]
    for z in trace:
        mem=z[:,:2].astype(int)
        a=m.probe(b,mem)
        assert np.array_equal(a,z[:,2])
        read=z[:,3].astype(int)
        assert np.array_equal(a==0,read==MISS)
        pick,c=m.choose(b,mem,a,read)
        assert np.array_equal(pick,z[:,4])
        gain=m.values(b,c)
        audit,offer=decide(gain[:,:,0],c,hz['value'])
        assert np.array_equal(audit,z[:,5])
        assert np.allclose(offer,z[:,12],atol=1e-12,rtol=1e-10)
        assert np.allclose(b,z[:,8:12],atol=1e-12,rtol=1e-10)
        alt,_=decide(x.exact_cost(b,c),c,hz['value'])
        ig,_=decide(gain[:,:,1],c,hz['info'])
        ig2,_=decide(x.information(b,c),c,hz['info'])
        changes.append([sum(audit>=0),sum(alt>=0),sum(audit!=alt),sum(ig>=0),sum(ig2>=0),sum(ig!=ig2)])
        extra=z[:,6].astype(int)
        assert np.array_equal(audit<0,extra==MISS)
        code=mem[np.arange(n),pick]
        s=np.where((c>=4)&(c<36),read,MISS)
        p=np.where(c>=36,read,MISS)
        assert not np.any(((audit==0)&(s!=MISS))|((audit==1)&(p!=MISS)))
        s=np.where(audit==0,extra,s)
        p=np.where(audit==1,extra,p)
        b=m.learn(b,code,s,p,z[:,7])
    r=dict(steps=t0*n,**dict(zip(['value','direct_value','value_diff','info','direct_info','info_diff'],
         np.sum(changes,axis=0))))
    print('Isolated replay passed',r)
    save('replay.csv',[r])

if __name__=='__main__':
    main()
