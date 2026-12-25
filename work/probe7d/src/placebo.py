"""Additional, independently seeded tests after DRSI feedback. No fixed trajectory replay."""
from trial import *
from stats7d import cutoff,process
from active import episodes,pack
CHALLENGE=['old','reuse','read_only','value','blind','sham','opposite']
CHECKSEED=778123

class Challenge(Controller):
    def __init__(self,lib,n,gate):
        super().__init__(lib,CHALLENGE,n,gate)
        self.isvalue|=np.isin(self.pols,['read_only','blind','sham','opposite'])
        self.uses|=np.isin(self.pols,['blind','sham','opposite'])
        self.force=np.zeros(len(self.idx),bool)
        self.forced=np.zeros(len(self.idx),int)
        self.opposite=self.pols=='opposite'
        self.sham=self.pols=='sham'
        self.blind=self.pols=='blind'
    def select(self,first):
        pick=super().select(first)
        ix=np.flatnonzero(self.force)
        self.forced[ix]+=1
        pick[ix]=1-pick[ix]
        self.code[ix]=self.mem[ix,pick[ix]]
        a=self.a[ix]
        seen=(a>0)&((a>2)==pick[ix])
        self.c[ix]=np.where(seen,4+32*((a-1)%2)+8*self.code[ix]+first[ix],self.code[ix])
        return pick
    def review(self):
        audit,buy=super().review()
        self.force=self.opposite&buy
        self.hide=self.blind&buy
        self.replace=self.sham&buy
        charged=buy&~self.force
        billed=np.where(self.force,-1,audit)
        self.audit=np.where(self.hide,-1,billed)
        return billed,charged

def donors(raw,m,n,seed):
    samples=pack(episodes(raw,80000,seed)[0],m.bounds,1)
    rng=np.random.default_rng(seed+1)
    out=np.zeros((T,n,4,2),np.int8)
    for j,k in np.ndindex(4,2):
        out[:,:,j,k]=rng.choice(samples[samples[:,0]==j,k+1],size=(T,n))
    return out

def run_check(lib,mem,read,feedback,gate,fake):
    n=mem.shape[1]
    batch=np.tile(np.arange(n),len(CHALLENGE))
    a=Challenge(lib,n,gate)
    history=np.empty((len(mem),len(batch),5),np.int8)
    peaks=np.zeros(len(batch))
    for t in range(len(mem)):
        act=a.request(mem[t,batch])
        peaks=np.maximum(peaks,a.peak)
        first=np.full(len(batch),MISS,int)
        q=np.flatnonzero(act>0)
        first[q]=read[t,batch[q],(act[q]>2).astype(int),(act[q]-1)%2]
        pick=a.select(first)
        review,extra=a.review()
        second=np.full(len(batch),MISS,int)
        q=np.flatnonzero((a.audit>=0)&~a.replace)
        second[q]=read[t,batch[q],pick[q],review[q]]
        q=np.flatnonzero(a.replace)
        second[q]=fake[t,batch[q],a.code[q],review[q]]
        history[t]=np.column_stack([act,pick,review,extra,a.mode])
        a.observe(second,feedback[t,batch,pick])
    tape=history.reshape(len(mem),len(CHALLENGE),n,5)
    # Verify that a known missing measurement has no effect on any subsequent choices.
    blind=tape[:,CHALLENGE.index('blind')].copy()
    blind[...,2]=np.where(blind[...,3]==1,-1,blind[...,2])
    blind[...,3]=0
    np.testing.assert_array_equal(blind,tape[:,CHALLENGE.index('reuse')])
    return tape,peaks.reshape(len(CHALLENGE),n),a.forced

def main():
    gate=cutoff()
    print(stamp(),'start challenge',gate,flush=True)
    lib,va,te,scale=load()
    w=World(te,lib.m,scale,128,CHECKSEED)
    fake=donors(te,lib.m,w.n,CHECKSEED+891)
    output=[]
    for case in NULL+['rev_s','rev_p']:
        start,k=worldcase(w,lib.m,case)
        tape,peaks,forced=run_check(lib,w.obs[...,0],w.read,w.feedback,gate,fake)
        rows=score(w,case,start,k,CHALLENGE,tape,peaks)
        for r,f in zip(rows,forced,strict=True):r['forced']=f
        output+=rows
        print(stamp(),case,'blind control matched',flush=True)
    save('check_series',output)
    process('check_')

if __name__=='__main__':
    lock=Path('results/check.lock')
    lock.touch(exist_ok=False)
    try:main()
    finally:lock.unlink()
