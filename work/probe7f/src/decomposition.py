"""Descriptive decomposition and exact support checks following the primary experiment."""
from stats7f import *
from repair import save_check
def main():
    main=groups(read('series'),'policy')
    shadow=groups(read('shadow'),'policy')
    boot=resamples(N,811941)
    record=[]
    for name,scenes in GROUPS.items():
        def mean(policy,field):return combine(main,scenes,policy,field)
        def fees(policy):return PRICE*(mean(policy,'review')+mean(policy,'buy'))/T
        delta=mean('grid','loss')-mean('joint','loss')
        step=combine(shadow,scenes,'joint','saving')
        flow=(mean('grid','loss')-fees('grid')-step)-(mean('joint','loss')-fees('joint'))
        bill=fees('grid')-fees('joint')
        np.testing.assert_allclose(step+flow+bill,delta,atol=1e-14,rtol=0)
        for term,x in [('same_history',step),('changed_history',flow),('review_fee',bill),('net',delta),
                       ('grid_minus_map',mean('grid','loss')-mean('map','loss'))]:
            record.append(dict(case=name,term=term,**ci(x,boot)))
    save_check('decomposition',record)
    print(stamp(),'All identities matched within 1e-14.',flush=True)
    lib,_,_,_=load()
    tables=Tables(lib)
    like=tables.mix
    tests=[]
    for k,c,j in np.ndindex(2,4,5):
        alt=2+k*5+j
        # Axes after indexing are remaining observation, outcome, explanation.
        hidden=like[c,MISS,:,:,:] if k==0 else like[c,:,MISS,:,:]
        present=like[c,:8,MISS,:,:] if k==0 else like[c,MISS,:8,:,:]
        gap=np.max(np.abs(hidden[...,0]-hidden[...,alt]))
        observed=.5*np.abs(present[...,0]-present[...,alt]).sum()
        marginal=np.max(np.abs(present[...,0].sum(1)-present[...,alt].sum(1)))
        assert gap<1e-12 and marginal<1e-12
        tests.append(dict(channel=k,code=c,level=LEVELS[j],missing_max_delta=gap,
                          read_only_max_delta=marginal,paired_tv=observed))
    save_check('identity',tests)
    print(stamp(),len(tests)*9*8,'hidden and',len(tests)*8,'reading-only probabilities matched.',flush=True)
if __name__=='__main__':main()
