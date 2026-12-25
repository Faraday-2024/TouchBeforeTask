"""Independent sequential and information-isolation checks for the 07C trial."""
from contexts import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import read,column
from challenge import scores

def validate():
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    p=Params(tr,scale,m)
    # A table simplification derived after seeing the fitted training parameters.
    ranks=np.argsort(np.argsort(-p.score,axis=1),axis=1)+1
    simple=[]
    for k in (0,1):
        for remaining in range(1,L+1):
            admit=p.score[k]>=p.stop[remaining-1,k]
            number=4 if remaining==1 else (2 if k==0 or remaining==2 else 1)
            np.testing.assert_array_equal(admit,ranks[k]<=number)
            for code in range(4):
                simple.append(dict(channel=k,remaining=remaining,code=code,rank=ranks[k,code],
                                   threshold=p.stop[remaining-1,k],buy=int(admit[code])))
    save('reduced_rule',simple)
    print('Reduced rule verified for all',len(simple),'channel/remaining/code combinations.')
    w=World(te,m,scale,8,755972)
    worldcase(w,m,'rev_s')
    tape,obs,b,(supp,blocks,expired,_)=log(m,w.obs[...,0],w.read,w.feedback,w.which,p,w.seed)
    assert expired.sum()==0
    # Independent opportunity-by-opportunity decision for the fitted value policy.
    expected=np.full((T,w.n),-1,int)
    for j in range(w.n):
        used=False
        left=0
        for t in range(T):
            if not (tape[t,j,1]==MISS and tape[t,j,2]==MISS):
                continue
            if left==0:
                if t>T-LIMIT:break
                left=L
                used=False
                x,y=b[t,j,1:3]
                ch=int(y>x) if x!=y else w.which[t,j]
            rank=ranks[ch,tape[t,j,0]]
            if (not used) and (left==1 or rank==1 or (rank==2 and (ch==0 or left==2))):
                expected[t,j]=ch
                used=True
            left-=1
    np.testing.assert_array_equal(expected,supp[POL.index('value'),:,:,0])
    # Delete all private evaluator data and poison the unchosen outcomes.
    w.feedback[np.arange(T)[:,None],np.arange(w.n),1-tape[...,3]]=np.nan
    w.y=w.state=w.line=w.aged=w.label=None
    tape2,o2,b2,meta=log(m,w.obs[...,0],w.read,w.feedback,w.which,p,w.seed)
    for x,y in zip([tape,obs,b,supp],[tape2,o2,b2,meta[0]]):np.testing.assert_array_equal(x,y)
    # Keep only the exact history needed by one strategy. Future information
    # and invisible reads may not affect any scheduling decision.
    data=w.read.copy()
    allowed=np.zeros_like(data,bool)
    t,j=np.nonzero(tape[...,4]>0)
    a=tape[t,j,4]
    allowed[t,j,(a>2).astype(int),(a-1)%2]=True
    t,j=np.nonzero(tape[...,5]>=0)
    allowed[t,j,tape[t,j,3],tape[t,j,5]]=True
    t,j=np.nonzero(expected>=0)
    allowed[t,j,tape[t,j,3],expected[t,j]]=True
    data[~allowed]=MISS
    t3,o3,b3,s3=log(m,w.obs[...,0],data,w.feedback,w.which,p,w.seed)
    for x,y in zip([tape,obs,b,supp[2]],[t3,o3,b3,s3[0][2]]):np.testing.assert_array_equal(x,y)
    print('Independent value replay; hidden state, unchosen feedback and unbought readings masked:',T*w.n,'steps.')
    # No future observations may alter any causal schedule prefix.
    tcut=1117
    mem=w.obs[...,0].copy()
    mem[tcut:]=3-mem[tcut:]
    w.feedback[tcut:]=2.
    t4,o4,b4,s4=log(m,mem,w.read,w.feedback,w.which,p,w.seed)
    np.testing.assert_array_equal(supp[:,:tcut],s4[0][:,:tcut])
    for ii in range(len(POL)):
        ch,vals=supp[ii,:,:,0],supp[ii,:,:,1]
        tape[...,6]=np.where(ch>=0,ch,MISS)
        tape[...,7]=np.where(ch>=0,vals,MISS)
        target=scores(m,tape,obs,ch,vals)
        for method,metric,guess in metrics(m,tape,obs,b,'coin'):
            if method=='sign':
                np.testing.assert_array_equal(target[0],metric)
                np.testing.assert_array_equal(target[1],guess)
    print('All online prefixes invariant to a changed suffix; challenge detector matches 07B.')
    c=read('challenge_cal')
    for h in read('challenge_cuts'):
        x=column([r for r in c if r['policy']==h['policy']],'peak')
        a,q=float(h['threshold']),float(h['tie'])
        assert abs(np.mean(x>a)+q*np.mean(x==a)-.05)<1e-12
    print('All six mixed-null randomized calibration checks passed.')

if __name__=='__main__':validate()
