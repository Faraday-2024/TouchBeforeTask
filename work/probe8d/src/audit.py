"""Independent CPU recomputation. Requires only NumPy, data/trials.csv, data/real.npz and results/."""
import csv, hashlib, itertools, math, pathlib, sys
import numpy as np
def rows(path):return list(csv.DictReader(open(path,encoding='utf8')))
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=2e-7)
def val(r,k):return float(r[k])
def main():
    m=rows('data/trials.csv')
    assert len(m)==len(set(r['touch_sha'] for r in m))==len(set(r['start']for r in m))==300
    assert sorted(int(r['id'])for r in m)==list(range(300))
    labels=np.asarray([r['content'] for r in m])
    act=np.asarray([int(r['action']=='rotation')for r in m])
    dates=np.asarray([r['date']for r in m])
    n=0;loss=[];mask=[]
    with np.load('data/real.npz',allow_pickle=False)as data:
        for i,r in enumerate(m):
            assert int(r['id'])==i
            x=np.zeros(144*2944,dtype='<f4')
            x[data['index'+str(i)]]=data['value'+str(i)]
            assert hashlib.sha256(x.tobytes()).hexdigest()==r['touch_sha']
            mask.append(x.reshape((144,-1))[16:80].any(axis=0))
            sig=data['joint'+str(i)][-64:,-1,:].astype(float)
            loss.append(math.sqrt(np.var(sig,axis=0).mean()))
            dt=data['offset'+str(i)]
            assert np.isfinite(dt).all() and dt.shape==(2,144)
            assert max(abs(np.max(abs(dt),1)*1000-[float(r['touch_ms']),float(r['joint_ms'])]))<.0006
    loss=np.array(loss)
    combos=list(itertools.combinations(sorted(set(labels)),2))
    detail=rows('results/detail.csv')
    assert len(detail)==700
    assert len({(r['fold'],r['action'],r['method'],r['seed'])for r in detail})==700
    with np.load('results/memory.npz',allow_pickle=False)as mem:
        assert len(mem.files)==360
        for i,(left,right) in enumerate(combos):
            test=(labels==left)|(labels==right)
            assert test.sum()==120
            keep=np.flatnonzero(np.asarray(mask)[~test].any(axis=0))
            np.testing.assert_array_equal(keep,mem['keep_'+str(i)])
            day='split' if len(set(dates[test&(act==1)]))>1 else 'same'
            for r in detail:
                if int(r['fold'])!=i:continue
                k=int(r['action'])
                assert (r['left'],r['right'],r['day'])==(left,right,day)
                method=r['method']
                z=mem['_'.join([method,str(i),r['seed']])].astype(float)
                assert np.isfinite(z).all()
                for j in [0,1]:z[act==j]-=z[(act==j)&~test].mean(0)
                z/=np.clip(np.sqrt((z[~test]**2).mean(0)),1e-6,None)
                q=test&(act==k)
                g=test&~q
                assert q.sum()==g.sum()==60
                wins=0.
                for a0 in [left,right]:
                    v=z[q&(labels==a0)]
                    def dists(p):
                        return np.linalg.norm(v[:,None,:]-z[g&p][None,:,:],axis=2)
                    pos=dists(labels==a0)
                    neg=np.sort(dists(labels!=a0),axis=1)
                    for u,vv in zip(pos,neg):
                        wins+=30*30-(np.searchsorted(vv,u,'left').sum()+np.searchsorted(vv,u,'right').sum())/2
                check(wins/(60*30*30),val(r,'acc'))
                sel=~test&(act==k)
                tr=z[sel];y=loss[sel]
                # Primal ridge by singular value decomposition, independent of dual solver.
                U,S,V=np.linalg.svd(tr,full_matrices=False)
                w=V.T@((U.T@(y-y.mean()))*S/(S**2+1))
                dif=z[q]@w+y.mean()-loss[q]
                check([np.mean(dif**2),np.mean(np.abs(dif)),np.mean(dif**2)/np.var(y),np.var(y)],[val(r,key) for key in ['mse','mae','norm','var']])
                n+=1
    folds=rows('results/folds.csv')
    summary=rows('results/summary.csv')
    gates=rows('results/gates.csv')
    assert (len(folds),len(summary),len(gates))==(150,30,14)
    for r in folds+summary:
        h=[row for row in detail if row['method']==r['method'] and row['day']==r['day'] and ('fold' not in r or row['fold']==r['fold'])]
        for key in ['acc','mae','norm']:check(np.mean([val(j,key)for j in h]),val(r,key))
        if 'fold' not in r:
            for k,key in enumerate(['vertical_to_rotation','rotation_to_vertical']):
                check(np.mean([val(j,'acc')for j in h if j['action']==str(k)]),val(r,key))
            for key in ['acc','norm']:
                agg=[np.mean([val(j,key)for j in h if j['seed']==k]) for k in set(j['seed']for j in h)]
                check([np.min(agg),np.max(agg)],[val(r,key+'_minseed'),val(r,key+'_maxseed')])
    for r in gates:
        key=r['metric']
        def scores(meth):
            return {j['fold']:val(j,key)for j in folds if j['method']==meth and j['day']=='same'}
        lhs=scores('future');rhs=scores(r['other'])
        assert len(lhs)==len(rhs)==4
        gain=np.array([(lhs[a]-rhs[a])*(1 if key=='acc'else -1)for a in lhs])
        check([np.mean(gain),np.min(gain),sum(gain>0)],[val(r,k)for k in ['delta','min_delta','wins']])
        strict=r['other'] in ['blank','shuffle']
        assert (gain.min()>0 if strict else gain.mean()>0)==bool(int(r['passed']))
    print('PASS: 300 input hashes and physical targets, 10 train-only channel masks,',n,'one-shot and ridge rows, 150 paired averages, 30 summaries, 14 decisions.')
if __name__=='__main__':main()
