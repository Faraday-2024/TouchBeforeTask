from audit import *
def expected():
    r=next(r for r in read('codes')if r['method']=='conditionalBit')
    result=[]
    for param,probe in [(.5,False),(.5,True),(float(r['p0']),False),(float(r['p1']),False)]:
        plan=grid(param,40000)[2];dist=law(param);cost=np.zeros(33);msg=np.zeros(33)
        def calc(i,p,prev,bit,wt,amt):
            if i==32:
                cost[:]+=amt*wt;msg[:]+=bit*wt
                return
            h=dist[i+1]/dist[i+1:].sum()if i<31 else 0.
            extra=(i==27 and probe and not prev)
            obs=extra or plan[i][round(p*40000)]
            for b in ([0,1]if obs else [-1]):
                q=(4*p/(1+3*p)if b else p/(4-3*p))if obs else p
                w=wt*np.where((np.arange(33)<=i)==b,.8,.2)if obs else wt
                payment=1.5*obs+(2*(np.arange(33)>i)if q>.5+1e-10 else 1)
                calc(i+1,q+(1.-q)*h,b if obs else prev,bit or (extra and b),w,amt+payment)
        calc(0,0.,1,False,np.ones(33),np.zeros(33))
        result.append((cost,msg))
    base=law(.5)@result[0][0];new=law(.5)@result[1][0]
    future=0.
    for f in [0.,1.]:
        p=law(f)@result[1][1]
        future+=.5*(law(f)@((1.-p)*result[2][0]+p*result[3][0]))
    value=base-new+16*(base-future)
    print('cost-grid execution: base, intervention, later, saving',base,new,future,value,flush=True)
    assert abs(value-float(r['same']))<1e-8
if __name__=='__main__':
    expected()
    draws=[]
    for seed in range(1928102,1928106):
        print('seed',seed,flush=True);draws.append(sample(seed))
    d=np.concatenate(draws);s=d.std(ddof=1)/np.sqrt(len(d))
    print('additional total',len(d),d.mean(),d.mean()-1.96*s,d.mean()+1.96*s)
