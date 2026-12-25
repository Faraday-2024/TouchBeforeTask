"""Offline falsifications: remove true context information, retain position or category."""
from contexts import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import read,paired,column
from test_channels import roll

VSEED=755017
ESEED=756053
ORDER=['value','permuted','position','same_code','random','half']
NAMES=NULL+['rev_s','rev_p']

def scores(m,tape,obs,chan,val):
    # Same sign detector as 07B, without the probability residual calculation.
    code=tape[...,0]
    actual=np.sign(obs-m.avg[code])
    score=[]
    for j in range(2):
        x=np.where(chan==j,val,tape[...,j+1])
        effect=np.sign(m.pred[j,code,x%8]-m.avg[code])
        use=(x!=MISS)&(effect!=0)
        n=roll(use)
        vote=roll(-use.astype(float)*effect*actual)
        score.append(np.where(n>=4,vote/np.sqrt(np.maximum(n,1)),-99))
    return np.maximum(*score),(score[1]>score[0]).astype(np.int8)

def reassign(tape,supp,blocks,expired,p,seed):
    assert expired.sum()==0
    n=len(blocks)
    # With no expired blocks, the complete blocks are a contiguous prefix of eligible rows.
    mask=(tape[...,1]==MISS)&(tape[...,2]==MISS)
    times=np.flatnonzero(mask.T.ravel())
    offset=np.r_[0,np.cumsum(mask.sum(0))[:-1]]
    rep=np.repeat(np.arange(n),blocks)
    within=np.arange(len(rep))-np.repeat(np.r_[0,np.cumsum(blocks)[:-1]],blocks)
    ts=times[offset[rep,None]+within[:,None]*L+np.arange(L)]%T
    assert np.all(ts[:,-1]-ts[:,0]<LIMIT)
    code=tape[ts,rep[:,None],0]
    original=supp[POL.index('value'),:,:,0][ts,rep[:,None]]
    assert np.all((original>=0).sum(1)==1)
    k=original.max(1).astype(int)
    slot=original.argmax(1)
    ix=np.arange(len(k))
    def stopping(labels):
        hit=p.score[k[:,None],labels]>=p.stop[L-1-np.arange(L),k[:,None]]
        assert hit[:,-1].all()
        return hit.argmax(1)
    np.testing.assert_array_equal(stopping(code),slot)
    rng=np.random.default_rng(seed+18011)
    permuted=stopping(np.take_along_axis(code,rng.random(code.shape).argsort(1),axis=1))
    shuffled=slot.copy()
    for j in range(n):
        for c in (0,1):
            loc=(rep==j)&(k==c)
            shuffled[loc]=rng.permutation(slot[loc])
            assert np.array_equal(np.bincount(shuffled[loc],minlength=L),np.bincount(slot[loc],minlength=L))
    same=code==code[ix,slot][:,None]
    match=np.where(same,rng.random(code.shape),-1.).argmax(1)
    assert np.array_equal(code[ix,match],code[ix,slot])
    for name,new in [('value',slot),('permuted',permuted),('position',shuffled),('same_code',match)]:
        ch=np.full(mask.shape,-1,np.int8)
        ch[ts[ix,new],rep]=k
        assert np.all(mask[ch>=0])
        np.testing.assert_array_equal((ch>=0).sum(0),blocks)
        if name=='value':np.testing.assert_array_equal(ch,supp[POL.index('value'),:,:,0])
        yield name,ch
    for name in ['random','half']:yield name,supp[POL.index(name),:,:,0]

def run(w,m,p,case,cut=None,common=None):
    t0,target=worldcase(w,m,case)
    tape,obs,_,(supp,blocks,expired,free)=log(m,w.obs[...,0],w.read,w.feedback,w.which,p,w.seed)
    u=np.random.default_rng(w.seed+17834+NAMES.index(case)).random(w.n)
    j=np.arange(w.n)
    out=[]
    for label,chan in reassign(tape,supp,blocks,expired,p,w.seed):
        r,c=np.nonzero(chan>=0)
        val=np.full_like(chan,MISS)
        val[r,c]=w.read[r,c,tape[r,c,3],chan[r,c]]
        metric,guess=scores(m,tape,obs,chan,val)
        peak=metric.max(0)
        if cut is None:
            out.extend(dict(case=case,policy=label,rep=i,peak=peak[i]) for i in j)
            continue
        slot_value=p.score[chan[r,c],tape[r,c,0]]
        quality=np.bincount(c,weights=slot_value,minlength=w.n)/blocks
        unchanged=np.bincount(c,weights=(supp[POL.index('value'),r,c,0]>=0).astype(int),minlength=w.n)/blocks
        for rule in ['mixed5','common']:
            th,q=cut[label] if rule=='mixed5' else (common,0.)
            cross=(metric>th)|((metric==th)&(u<q))
            ix=cross.argmax(0)
            first=np.where(cross.any(0),ix+W-1,T)
            hit=(t0>=0)&(first>=t0)&(first<t0+384)
            correct=hit&(guess[ix,j]==target)
            out.extend(dict(case=case,rule=rule,policy=label,rep=i,extra=blocks[i],quality=quality[i],
                     same_slot=unchanged[i],t0=t0[i],first=first[i],alarm=int(first[i]<T),peak=peak[i],
                     hit=int(hit[i]),correct=int(correct[i]),coin=u[i],guess=int(guess[ix[i],i]) if first[i]<T else -1) for i in j)
    return out

def summary():
    data=read('challenge_scores')
    cuts={r['policy']:(float(r['threshold']),float(r['tie'])) for r in read('challenge_cuts')}
    common=float(next(r for r in read('thresholds') if r['method']=='sign')['common'])
    boot=np.random.default_rng(756409).integers(0,128,(20000,128))
    agg=[];out=[]
    for name in NAMES:
        for rule in ['mixed5','common']:
            sample=[r for r in data if r['case']==name and r['rule']==rule]
            groups={}
            for k in ORDER:
                g=[v for v in sample if v['policy']==k]
                assert np.array_equal(column(g,'rep'),np.arange(128))
                h,q=cuts[k] if rule=='mixed5' else (common,0.)
                peak=column(g,'peak')
                test=(peak>h)|((peak==h)&(column(g,'coin')<q))
                assert np.array_equal(test,column(g,'alarm'))
                if k=='value':const=column(g,'extra')
                np.testing.assert_array_equal(column(g,'extra'),const)
                agg.append(dict(case=name,rule=rule,policy=k,alarms=int(test.sum()),hits=int(column(g,'hit').sum()),
                    located=int(column(g,'correct').sum()),mean_quality=column(g,'quality').mean(),
                    same_slot=column(g,'same_slot').mean(),extra=const.mean()))
                groups[k]=column(g,'correct')
            if name.startswith('rev'):
                for k in ORDER[1:]:
                    out.append(dict(case=name,rule=rule,other=k,**paired(groups['value'],groups[k],boot)))
    save('challenge_summary',agg);save('challenge_pairs',out)

def main():
    tr,va,te,scale=bank()
    m=Model6(tr,scale,q=2)
    p=Params(tr,scale,m)
    w=World(va,m,scale,96,VSEED)
    cal=[]
    for name in NULL:
        cal+=run(w,m,p,name)
        print(stamp(),'challenge cal',name,flush=True)
    save('challenge_cal',cal)
    cuts={}
    for k in ORDER:
        v=column([r for r in cal if r['policy']==k],'peak')
        threshold=np.sort(v)[::-1][int(.05*len(v))]
        tie=(.05*len(v)-(v>threshold).sum())/(v==threshold).sum()
        assert 0<=tie<=1
        assert abs((v>threshold).mean()+tie*(v==threshold).mean()-.05)<1e-12
        cuts[k]=threshold,tie
    save('challenge_cuts',[dict(policy=k,threshold=h,tie=q) for k,(h,q) in cuts.items()])
    common=float(next(r for r in read('thresholds') if r['method']=='sign')['common'])
    del w
    w=World(te,m,scale,128,ESEED)
    data=[]
    for name in NAMES:
        data+=run(w,m,p,name,cuts,common)
        print(stamp(),'challenge test',name,flush=True)
    save('challenge_scores',data)
    summary()
if __name__=='__main__':
    if Path('results/challenge_summary.csv').exists():raise SystemExit('Existing challenge protected.')
    lock=Path('results/challenge.lock')
    with lock.open('x') as f:f.write(str(os.getpid())+' '+stamp())
    try:main()
    finally:lock.unlink(missing_ok=True)
