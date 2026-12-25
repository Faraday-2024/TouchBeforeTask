"""Independent recomputation with only NumPy. No import from model code or evaluation scripts."""
import numpy as np,hashlib,csv,itertools,sys
from pathlib import Path
from collections import defaultdict
def read(f):
    with open(f,encoding='utf8')as h:return list(csv.DictReader(h))
def check(x,y,tag=''):
    if not np.allclose(x,y,rtol=1e-6,atol=1e-7,equal_nan=True):raise AssertionError((tag,x,y))
def scalar(f):return float(f)
def data():
    m=read('data/trials.csv')
    pressure=[];spread=[];effort=[]
    assert len(m)==len(set(r['touch_sha']for r in m))==300
    with np.load('data/real.npz',allow_pickle=False)as z:
        for i,row in enumerate(m):
            assert int(row['id'])==i
            idx=z['index'+str(i)];v=z['value'+str(i)].astype(float)
            raw=np.zeros(2944*144,'<f4')
            raw[idx]=v
            assert hashlib.sha256(raw.tobytes()).hexdigest()==row['touch_sha']
            tot=np.bincount(idx//2944,weights=v,minlength=144)
            pressure.append(tot[16:])
            spread.append((tot**2/np.bincount(idx//2944,weights=v*v,minlength=144))[16:])
            j=z['joint'+str(i)][-64:,-1].astype(float)
            effort.append(np.linalg.norm(j-j.mean(0))/np.sqrt(j.size))
    p=np.array(pressure);b=np.array(spread)
    def get(start,end,last):
        return np.array([p[:,start:end].mean(1),p[:,start:end].std(1),b[:,start:end].mean(1),last]).T
    y=get(64,128,effort)
    carry=get(0,64,np.repeat(np.nan,300))
    late=p[:,64:].reshape(-1,8,8).mean(-1)
    def v(x):
        u=x[:,:64]
        return [u.mean(1),u.std(1),u.max(1),np.linalg.norm(np.diff(u),axis=1)/np.sqrt(63)]
    simple=dict(stats=np.array(v(p)+v(b)).T,total=np.array(v(p)+[p[:,:64].min(1),*np.percentile(p[:,:64],[10,90],axis=1),p[:,63]]).T,blank=np.zeros((300,8)))
    return m,y,carry,late,simple
def run():
    for line in Path('docs/inputs.sha256').read_text().splitlines():
        h,fn=line.split('  ')
        assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==h,fn
    m,y,carry,late,simple=data()
    labels=np.array([r['content']for r in m])
    act=np.array([int(r['action']=='rotation')for r in m])
    time=np.array([float(r['start'])for r in m])
    detail=read('results/detail.csv');direct=read('results/direct.csv')
    ids=lambda r:tuple(r[j]for j in ('fold','action','method','seed'))
    rec={(ids(r),r['task'],r['rule']):r for r in detail}
    orig={ids(r):r for r in direct}
    assert len(rec)==len(detail)==16200 and len(orig)==len(direct)==570
    names=['level','variation','spread','effort'];n=0;nh=0
    with np.load('results/codes.npz',allow_pickle=False)as z,np.load('results/heads.npz',allow_pickle=False)as h:
        assert len(z.files)==450 and len(h.files)==270
        for f in range(15):
            group=sorted(set(labels))[f//3]
            for k in [0,1]:
                src=f%3 if f%3<2 else k
                s=np.flatnonzero((labels!=group)&(act==src))
                q=np.flatnonzero((labels==group)&(act==k))
                q=q[time[q].argsort()]
                assert len(s)==120 and len(q)==30
                base=np.mean((late[q[4:]]-carry[q[4:],0,None])**2)
                for key,r in orig.items():
                    if key[:2]!=(str(f),str(k)):continue
                    method=key[2]
                    if method=='carry':p=carry[q[4:],0,None]
                    else:
                        p=h['.'.join((key[0],key[2],key[3]))][q[4:]].astype(float)
                        if method in ['residual','res_shuf','spatial']:p+=carry[q[4:],0,None]
                    d=p-late[q[4:]]
                    mse=np.mean(d*d)
                    check([mse,np.mean(abs(d)),mse/base],[scalar(r[x])for x in ['mse','mae','ratio']],key)
                    nh+=1
                for key in sorted(set(k0 for k0,t,r in rec if k0[:2]==(str(f),str(k)))):
                    name=key[2]
                    if name=='carry':p=carry[q]
                    else:
                        mat=simple[name]if name in simple else z['.'.join((key[0],key[2],key[3]))].astype(float)
                        assert mat.shape==(300,8)
                        center=mat[s].mean(0);scale=mat[s].std(0).clip(1e-8)
                        x=(mat-center)/scale
                        U,S,V=np.linalg.svd(x[s],full_matrices=False)
                        y0=y[s].mean(0)
                        p=y0+x[q]@V.T@np.diag(S/(1+S**2))@U.T@(y[s]-y0)
                    for j,nm in enumerate(names):
                        if j==3 and name=='carry':continue
                        v=p[:,j];t=y[q,j]
                        a=v[:4]-v[:4].mean()
                        w=0 if a@a<=1e-16 else np.clip((a@(t[:4]-t[:4].mean()))/(a@a),0,1)
                        for rule,price,factor in [('raw',0,1.),('bias1',1,1.),('bias4',4,1.),('trust4',4,w)]:
                            r=rec[(key,nm,rule)]
                            assert r['content']==group and int(r['source'])==src and r['case']==('both'if f%3==2 else 'same' if src==k else 'new')
                            intercept=(t[:price]-factor*v[:price]).mean()if price else 0.
                            err=intercept+factor*v[4:]-t[4:]
                            mse=np.mean(err**2)
                            check([mse,abs(err).mean(),mse/t[4:].var(),factor],[float(r[i])for i in ['mse','mae','norm','weight']],(key,j,rule))
                            n+=1
    assert n==16200 and nh==570
    print('PASS: 300 sensor hashes, 450 codes, 270 native heads, 570 original scores and 16200 calibration rows.')
    def reduce_verify(raw,fn,idx,keys):
        b=defaultdict(list)
        for row in raw:b[tuple(row[k]for k in idx)].append([scalar(row[m])for m in keys])
        actual=read('results/'+fn+'.csv')
        assert len(b)==len(actual)
        for row in actual:
            check(np.mean(b.pop(tuple(row[k]for k in idx)),0),[scalar(row[k])for k in keys])
        assert not b
        return actual
    k=['case','content','action','method'];v=['mse','mae','norm','weight']
    blocks=reduce_verify(detail,'blocks',k+['task','rule'],v)
    od=reduce_verify(direct,'original',k,['ratio','mse','mae'])
    reduce_verify(blocks,'aggregate',['case','method','task','rule'],v)
    reduce_verify(od,'head_summary',['case','method'],['ratio','mse','mae'])
    reduce_verify([r for r in detail if r['case']=='new'],'seeds',['method','seed','task','rule'],['norm','mae'])
    gates=read('results/gates.csv')
    assert len(gates)==26
    for row in gates:
        native=row['task']=='direct'
        def select(meth,rule):
            d={}
            for r in (od if native else blocks):
                if r['case']=='new'and r['method']==meth and (native or (r['rule']==rule and r['task']==row['task'])):
                    d[(r['content'],r['action'])]=float(r['ratio'if native else 'norm'])
            assert len(d)==10
            return d
        x=select(row['model'],row['rule']);b=select(row['control'],row['other_rule'])
        diff={j:b[j]-x[j]for j in x}
        two=[np.mean([v for (c,a),v in diff.items()if a==k])for k in ['0','1']]
        ok=sum(v>0 for v in diff.values())
        check([np.mean(list(x.values())),np.mean(list(b.values())),*two,ok,int(ok>=8 and min(two)>0)],
             [float(row[nm])for nm in ['model_avg','control_avg','to_vertical','to_rotation','wins','passed']])
    print('PASS: 5 aggregate tables and 26 preregistered pairwise decisions.')
if __name__=='__main__':run()
