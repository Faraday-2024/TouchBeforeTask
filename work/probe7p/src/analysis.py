from util import *
fields="cut loss task fee early late expect alarm prealarm falseShare preFee loss64 late64 early64 wait seen right correct64 after tail tailRead reopen peak".split()
def build(data,size):
    x=pack(data,['world','policy'],fields,size)
    plans=sorted({p for _,p in x})
    for (w,p),a in x.items():
        v=lambda key:a[:,fields.index(key)]
        np.testing.assert_allclose(v('task')+v('fee'),v('loss'),rtol=0,atol=1e-12)
        np.testing.assert_allclose(.01*(v('early')+v('late')),v('fee'),rtol=0,atol=1e-12)
        assert np.all(v('early')>=v('late'))
        if w=='spoof':
            for key in ['early','late','early64','late64','wait','seen','peak','reopen']:
                assert np.array_equal(v(key),x['recover',p][:,fields.index(key)])
        if p=='myopic':assert np.all(v('early')==0)
    addgroups(x,plans,{'main':['never','recover','brief','renew']})
    return x,plans
if __name__=='__main__':
    x,p=build(read('main'),512)
    out=contrast('main',x,fields,['main','never','recover','brief','renew','fast','pulse','reverse','early','spoof'],p,[('planner',j)for j in p if j!='planner'],1819101,['loss','early','late','alarm','task','after','loss64','tail','expect'])
    summarize(x,['main'],p,fields,'loss task fee early late alarm'.split())
    summarize(x,['never','recover','brief','renew','fast','pulse','reverse','early','spoof'],['planner','burst','threshold','blind'],fields,'loss early late alarm wait seen right after'.split())
    view(out,['main'],['loss'])
    t=read('trace')
    first=next((r for r in t if int(r['read'])),None)
    print('initial read',first,'checks',sum(int(r['check']) for r in t))

