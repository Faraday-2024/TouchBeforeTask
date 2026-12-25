"""Randomized intermediate contact with common forced endpoint. Separate potential endpoints."""
from sources12 import *
def main(verify):
    tab,cal,raw,_=setup()
    n=24576
    seed=1332101
    rng=np.random.default_rng(seed)
    rs=reference_stream(tab,cal,raw,seed,24,False).reshape(3,n,2,2,3)
    j=np.arange(n)
    k=rng.integers(2,size=n);b=rng.integers(2,size=n)
    flags=cal.lik[k,b,1]>cal.lik[k,b,0]
    def abnormal(moment,bad):
        x=rs[moment,j,k,b,bad.astype(int)]
        return flags[j,x]
    failed=rng.random(n)<.6
    eligible=abnormal(0,failed)
    touch=rng.random(n)<.5
    middle=abnormal(1,failed)
    visible=np.where(eligible&touch,middle.astype(int),-1)
    assert np.array_equal(visible>=0,eligible&touch)
    natural=rng.random(n)
    repair=rng.random(n)<.5
    dropout=rng.random(n)<.8
    results=[]
    for time,prob in [('early',.4),('late',.7)]:
        original=failed&(natural>=prob)
        observed={}
        for case in ('wait','durable','short','selected','reset_null','reset_effect'):
            impact=case in ('durable','reset_effect') or (case=='short' and time=='early')
            remaining=original&~(touch&repair&impact)
            inclusion=eligible&~(touch&remaining&dropout&(case=='selected'))
            measured=np.zeros(n,bool) if case.startswith('reset_') else remaining
            ok=~abnormal(2,measured)
            observed[case]=ok
            mask=[inclusion&~touch,inclusion&touch]
            n0,n1=[int(x.sum()) for x in mask]
            p0,p1=[ok[x].mean() for x in mask]
            sem=np.sqrt(p1*(1-p1)/n1+p0*(1-p0)/n0)
            diff=p1-p0
            results.append(dict(endpoint=time,case=case,assigned=int(eligible.sum()),n_contact=n1,
                n_wait=n0,contact=p1,wait=p0,diff=diff,lo=diff-1.96*sem,hi=diff+1.96*sem))
        assert np.array_equal(observed['reset_effect'],observed['reset_null'])
        assert np.array_equal(observed['wait'],observed['selected'])
        assert np.array_equal(observed['short'],observed['wait' if time=='late' else 'durable'])
    print('Matched reset, dropout and brief-effect counterexamples.')
    table('endpoint',results,verify)
if __name__=='__main__':run_once('endpoint',lambda:main('--verify' in sys.argv))

