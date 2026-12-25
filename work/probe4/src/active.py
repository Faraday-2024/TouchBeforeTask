"""Sequential value of sensing. NumPy only. No policy receives test outcome or hidden parameter."""
from pathlib import Path
import csv
import itertools
import numpy as np

ROOT=Path("results")
COSTS=(0.,.02,.04,.08,.16,.32,.64,1.28)
PRICE=.08
N=8192
REPS=16
LABELS=['stop','slide_L','press_L','slide_R','press_R']
B=8
K=4
def save(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def bank():
    a=np.loadtxt(ROOT/'bank.csv',delimiter=',',skiprows=1)
    tr,va,te=[a[a[:,0]==k] for k in range(3)]
    assert list(map(len,(tr,va,te)))==[576,576,1024]
    y=tr[:,[6,8]]
    scale=np.abs(y[:,None,:]-y[None,:,:]).mean((0,1))/2
    return tr,va,te,scale

def sense(v,rng,sigma=1.):
    # v columns: probe press, probe shear, probe normal, later slide, later press
    # average of independent sample noise, one offset and gain per channel per encounter
    g=rng.standard_normal((len(v),4))
    z=rng.standard_normal((len(v),4))
    e=rng.standard_normal(v.shape)
    idx=[0,1,0,2,3]
    d=v*(1+sigma*.02*g[:,idx])+sigma*(.06*z[:,idx]+.05*e/np.sqrt([30,55,55,50,50]))
    return np.column_stack([d[:,1]/np.maximum(d[:,2],.1),-d[:,0],d[:,3],d[:,4]])

def pack(read,bounds,format_bits):
    f,k,s,p=[np.searchsorted(edge,x,side='right') for edge,x in zip(bounds,read.T)]
    if format_bits==1:
        m=(f//2)*2+k//2
    elif format_bits==2:
        m=f
    elif format_bits==0:
        m=k
    else:
        raise ValueError
    return np.stack([m,s,p],axis=-1)

def digits(x,mask):
    i=x[:,0]
    for a in range(2):
        if mask&(1<<a):
            i=i*B+x[:,a+1]
    return i

class Model:
    def __init__(self,tr,scale,fmt):
        self.fmt=fmt
        ix=np.tile(np.arange(len(tr)),48)
        x=sense(tr[ix][:,[3,4,5,9,10]],np.random.default_rng(4444))
        self.bounds=[np.quantile(t,np.arange(1,n)/n) for t,n in zip(x.T,[4,4,B,B])]
        obs=pack(x,self.bounds,fmt)
        y=tr[ix][:,[6,8]]/scale
        # No mapping between action IDs and target axes is used by any planning routine.
        self.mean={}
        self.trans={}
        self.count={}
        for mask in range(4):
            i=digits(obs,mask)
            n=K*B**mask.bit_count()
            count=np.bincount(i,minlength=n)
            total=np.array([np.bincount(i,weights=t,minlength=n) for t in y.T]).T
            mu=total/np.maximum(1,count[:,None])
            if mask:
                missing=np.where(count==0)[0]
                # Unseen branches revert to memory-only predictions.
                mu[missing]=self.mean[0][missing//(n//K)]
            self.mean[mask]=mu
            self.count[mask]=count
        for mask in range(3):
            for a in range(2):
                if mask&(1<<a):
                    continue
                nxt=mask|(1<<a)
                ids=np.arange(len(self.mean[nxt]))
                parent=ids//B if (mask,a)!=(2,0) else (ids//(B*B))*B+ids%B
                p=np.zeros((len(self.mean[mask]),len(ids)))
                p[parent,ids]=self.count[nxt]/np.maximum(1,self.count[mask][parent])
                ok=self.count[mask]>0
                assert np.allclose(p[ok].sum(1),1)
                assert np.allclose((p@self.mean[nxt])[ok],self.mean[mask][ok])
                self.trans[mask,a]=p

def nextmask(m,a):
    return m|(1<<a)

class Planner:
    def __init__(self,model,w):
        self.model=model
        self.mean={k:u@np.array([w,1-w]) for k,u in model.mean.items()}
        self.stop={}
        self.pick={}
        self.memo={}
        for m in range(16):
            if m.bit_count()>2:
                continue
            l,r=self.mean[m&3][:,None],self.mean[m>>2][None,:]
            self.stop[m]=np.minimum(l,r)
            self.pick[m]=np.where(np.abs(l-r)<1e-11,.5,(l>r).astype(float))

    def expect(self,m,a,future):
        assert not m&(1<<a)
        if a<2:
            return self.model.trans[m&3,a]@future
        return future@self.model.trans[m>>2,a-2].T

    def solve(self,price,limit=1,allowed=(0,1,2,3)):
        # Values conditioned on the current memory and visible purchases only.
        decisions={}
        value={}
        for m in sorted(self.stop,key=int.bit_count,reverse=True):
            if m.bit_count()>limit:
                continue
            v=self.stop[m].copy()
            d=np.zeros_like(v,dtype=int)
            if m.bit_count()<limit:
                for a in allowed:
                    if m&(1<<a):
                        continue
                    q=price+self.expect(m,a,value[nextmask(m,a)])
                    win=(q<v-1.e-10)
                    d[win]=a+1
                    v[win]=q[win]
            decisions[m]=d
            value[m]=v
        return decisions,value

    def open_loop(self,price):
        # Choose both actions before the first reading, also allow subsets of size 0 or 1.
        v=self.stop[0].copy()
        plan=np.zeros((K,K,2),int)
        for size in (1,2):
            for acts in itertools.combinations(range(4),size):
                m=sum(1<<a for a in acts)
                q=self.stop[m]
                for a in acts[::-1]:
                    m^=1<<a
                    q=price+self.expect(m,a,q)
                win=(q<v-1.e-10)
                plan[win,:size]=np.array(acts)+1
                v[win]=q[win]
        return plan,v

    def values(self):
        return np.array([self.stop[0]-self.expect(0,a,self.stop[1<<a]) for a in range(4)])

def episodes(raw,count,seed,sigma=1.,correlated=False):
    rng=np.random.default_rng(seed)
    if correlated:
        # Optional stress test: restrict the support, without changing a policy.
        u=np.argsort(np.argsort(raw[:,1]))/len(raw)
        v=np.argsort(np.argsort(raw[:,2]))/len(raw)
        pool=np.where(abs(u-v)<.10)[0]
    else:
        pool=np.arange(len(raw))
    ids=rng.choice(pool,size=(count,2))
    a=raw[ids.ravel()]
    obs=sense(a[:,[3,4,5,9,10]],rng,sigma)
    return obs,ids

def execute(pl,m,read,policy,depth=1,preplanned=False,override=None):
    # Action ids 1..4. Distinct objects have separate two-bit memories.
    n=len(m)
    actions=np.zeros((n,2),dtype=int)
    history=np.zeros((n,2,3),dtype=int)
    history[:,:,0]=m
    mask=np.zeros(n,dtype=int)
    stopped=np.zeros(n,dtype=bool)
    for t in range(depth):
        for h in np.unique(mask[~stopped]):
            idx=np.flatnonzero((mask==h)&(~stopped))
            l=digits(history[idx,0],h&3)
            r=digits(history[idx,1],h>>2)
            if override is not None:
                decision=override[idx,t]
            elif preplanned:
                decision=policy[m[idx,0],m[idx,1],t]
            else:
                decision=policy[h][l,r]
            actions[idx,t]=decision
            stopped[idx[decision==0]]=True
            for a in range(4):
                take=idx[decision==a+1]
                if len(take):
                    assert not h&(1<<a)
                    history[take,a//2,1+a%2]=read(take,a)
                    mask[take]|=1<<a
    choice=np.zeros(n)
    for h in np.unique(mask):
        idx=np.flatnonzero(mask==h)
        l=digits(history[idx,0],h&3)
        r=digits(history[idx,1],h>>2)
        choice[idx]=pl.pick[h][l,r]
    return actions,choice

def play(pl,x,policy=None,**kwargs):
    return execute(pl,x[:,:,0],lambda idx,a:x[idx,a//2,1+a%2],policy,**kwargs)

def metrics(actions,choice,y,price):
    regret=(1-choice)*y[:,0]+choice*y[:,1]-y.min(1)
    n=(actions>0).sum(1)
    tot=regret+price*n
    return dict(regret=regret.mean(),fee=price*n.mean(),total=tot.mean(),touches=n.mean(),
                none=(n==0).mean(),two=(n==2).mean(),
                slide=np.isin(actions[:,0],[1,3]).mean(),press=np.isin(actions[:,0],[2,4]).mean(),
                decision_tie=(choice==.5).mean())

def force(a,n):
    return np.column_stack([np.broadcast_to(a,n),np.zeros(n,dtype=int)])

def replace_type(action,new):
    return np.where(action==0,0,(action-1)//2*2+new)

def swap_type(action):
    return np.where(action==0,0,((action-1)^1)+1)

def emit_policy(pl,cost):
    one,v=pl.solve(cost)
    two,vt=pl.solve(cost,2)
    pre,vp=pl.open_loop(cost)
    assert np.all(vt[0]<=vp+1.e-8) and np.all(vp<=v[0]+1.e-8)
    return dict(one=(one,{}),two=(two,dict(depth=2)),pre=(pre,dict(depth=2,preplanned=True)))

def response(pl,x,y):
    # Realized conditional improvement for each possible purchase; offline diagnostics only.
    loss=[]
    for a in range(5):
        _,ch=play(pl,x,override=force(a,len(x)))
        loss.append((1-ch)*y[:,0]+ch*y[:,1]-y.min(1))
    idx=x[:,0,0]*K+x[:,1,0]
    cnt=np.bincount(idx,minlength=K*K)
    assert cnt.min()>0
    loss=np.stack([np.bincount(idx,weights=l,minlength=K*K)/cnt for l in loss])
    return (loss[:1]-loss[1:]).reshape(4,K,K),cnt.reshape(K,K)

def outcome(raw,ids,scale,w):
    return (raw[:,[6,8]]/scale@np.array([w,1-w]))[ids]

def test():
    tr,va,te,scale=bank()
    print('normalizers',scale)
    out,diag,swaps,ex=[],[],[],[]
    mainobs,mainid=episodes(te,N*REPS,30100)
    calobs,calid=episodes(va,32768,25000)
    stored={}
    for fmt in (1,2,0):
        mod=Model(tr,scale,fmt)
        test_x=pack(mainobs,mod.bounds,fmt).reshape(-1,2,3)
        val_x=pack(calobs,mod.bounds,fmt).reshape(-1,2,3)
        for w in ([.5,1.,0.] if fmt==1 else [.5]):
            pl=Planner(mod,w)
            full_y=outcome(te,mainid,scale,w)
            gains=pl.values()
            assert gains.min()>-1e-7
            val,_=response(pl,val_x,outcome(va,calid,scale,w))
            alt=np.argmax(np.concatenate([np.zeros((1,K,K)),val-PRICE]),axis=0)
            emp,cnt=response(pl,test_x,full_y)
            optimal=np.argmax(np.concatenate([np.zeros((1,K,K)),emp-PRICE]),axis=0)
            one,v=pl.solve(PRICE)
            for i,j in np.ndindex(K,K):
                for a in range(4):
                    diag.append(dict(fmt=fmt,w=w,left=i,right=j,count=cnt[i,j],action=LABELS[1+a],
                                     predicted=gains[a,i,j],validation=val[a,i,j],measured=emp[a,i,j],
                                     chosen=LABELS[one[0][i,j]],best_in_hindsight=LABELS[optimal[i,j]]))
            for cost in (COSTS if fmt==1 and w==.5 else (PRICE,)):
                methods=emit_policy(pl,cost)
                methods.update({'stop':({0:np.zeros((K,K),int)},{}),
                                'slide_only':(pl.solve(cost,1,(0,2))[0],{}),
                                'press_only':(pl.solve(cost,1,(1,3))[0],{})})
                if cost==PRICE:
                    methods['validation_table']=({0:alt},{})
                    methods['always_best']=({0:gains.argmax(0)+1},{})
                    methods['always_slide']=({0:np.ones((K,K),int)},{})
                    methods['always_press']=({0:np.full((K,K),2,int)},{})
                for rep in range(REPS):
                    sl=slice(rep*N,(rep+1)*N)
                    x,y=test_x[sl],full_y[sl]
                    def add(name,act,ch):
                        out.append(dict(fmt=fmt,w=w,cost=cost,rep=rep,method=name,**metrics(act,ch,y,cost)))
                    for name,(pol,kw) in methods.items():
                        act,ch=play(pl,x,pol,**kw)
                        add(name,act,ch)
                        if name=='one' and cost==PRICE:
                            a=act[:,0]
                            if w==.5:
                                stored[fmt,rep]=a.copy()
                            for ab,ar in [('swap',swap_type(a)),('matched_slide',replace_type(a,1)),
                                          ('matched_press',replace_type(a,2)),
                                          ('swap_side',np.where(a==0,0,((a-1)^2)+1)),
                                          ('shuffle',np.random.default_rng(701+rep).permutation(a))]:
                                add(ab,*play(pl,x,override=force(ar,len(x))))
                        if name=='two' and cost==PRICE and w==.5 and rep==0 and fmt==1:
                            # Examples are selected for distinct paths, not evidence on their own.
                            paths=set()
                            for t,(a,b) in enumerate(act):
                                key=(x[t,0,0],x[t,1,0],a,b)
                                if key in paths:
                                    continue
                                paths.add(key)
                                def reading(q):
                                    return int(x[t,(q-1)//2,1+(q-1)%2]) if q else ''
                                ex.append(dict(row=t,left=key[0],right=key[1],a1=LABELS[a],r1=reading(a),
                                               a2=LABELS[b],r2=reading(b),choose_right=ch[t],
                                               loss_left=y[t,0],loss_right=y[t,1]))
            print('experiment',fmt,w,'complete')
    for r in range(REPS):
        a=stored[2,r]
        b=stored[0,r]
        both=(a>0)&(b>0)
        swaps.append(dict(rep=r,any_action_change=(a!=b).mean(),both=both.mean(),
                          type_switch_all=(both&(a%2!=b%2)).mean(),
                          type_switch_if_both=np.mean(a[both]%2!=b[both]%2),
                          expected_direction=(both&(a%2==0)&(b%2==1)).mean()))
    save('by_rep.csv',out)
    save('states.csv',diag)
    save('switch.csv',swaps)
    save('paths.csv',ex)
    keys=['fmt','w','cost','method']
    means=[]
    for key in sorted({tuple(row[k] for k in keys) for row in out}):
        group=[row for row in out if tuple(row[k] for k in keys)==key]
        assert len(group)==REPS
        groupmean=dict(zip(keys,key))
        for k in list(group[0])[5:]:
            groupmean[k]=np.mean([a[k] for a in group])
        means.append(groupmean)
    save('summary.csv',means)
    con=[]
    for r in range(REPS):
        z={a['method']:a['total'] for a in out if a['rep']==r and a['fmt']==1 and a['w']==.5 and a['cost']==PRICE}
        con.append(dict(rep=r,best_single_minus_one=min(z['press_only'],z['slide_only'])-z['one'],
                    stop_minus_one=z['stop']-z['one'],swapped_minus_one=z['swap']-z['one'],
                    open_minus_two=z['pre']-z['two'],one_minus_two=z['one']-z['two']))
    save('contrasts.csv',con)
    for k in list(con[0])[1:]:
        v=np.array([a[k] for a in con])
        print(k,v.mean(),np.quantile(v,[.05,.95]))
if __name__=='__main__':
    test()
