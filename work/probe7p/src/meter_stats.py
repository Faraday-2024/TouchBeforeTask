from util import *
fields="loss task fee early normal anchor alarm changed found solved delay window tail preAnchor postAnchor first oldFinal".split()
def collect():
    x=pack(read('meter'),['world','policy'],fields,256)
    p=sorted({p for _,p in x})
    for (w,r),v in x.items():
        f=lambda k:v[:,fields.index(k)]
        np.testing.assert_allclose(f('loss'),f('task')+f('fee'),rtol=0,atol=1.e-12)
        np.testing.assert_allclose(f('fee'),.01*(f('early')+f('normal'))+.025*f('anchor'),rtol=0,atol=1.e-12)
        assert np.all(f('early')>=f('normal')+f('anchor'))
        assert np.all(f('delay')<=f('window'))
        assert np.all(f('solved')<=f('found'))
        if w=='both' or (w in ('lag','gone','late') and r=='normal'):
            for k in ['early','normal','anchor','oldFinal','first']:assert np.array_equal(f(k),x['stable',r][:,fields.index(k)])
    return x,p
if __name__=='__main__':
    x,p=collect()
    w=['mixed','stable','clear','lag','both','gone','late']
    a=contrast('meter',x,fields,w,p,[('choose',r) for r in p if r!='choose'],1849101,'loss task fee alarm solved anchor tail'.split())
    summarize(x,['mixed'],p,fields,'loss task fee early normal anchor alarm found solved'.split())
    summarize(x,w[1:],['choose','normal','anchor','fixed','old'],fields,'loss normal anchor alarm found solved delay'.split())
    view(a,['mixed','lag','both'],['loss'])
    for z in w:
        v=x[z,'choose']
        q=lambda k:v[:,fields.index(k)]
        print(z,*[(k,int(q(k).sum()))for k in ['changed','alarm','found','solved']],'mean elapsed, capped',round(q('delay').sum()/max(1,q('changed').sum()),3),'paid anchor',sum(q('anchor')>0))
