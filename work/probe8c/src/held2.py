from commit2 import *
from target import run
from branches import replay
def main():
    verify('reuse/decisions.sha256')
    locked=np.load('reuse/decisions.npz')
    bank=np.load('reuse/initial.npz');fut=np.load('reuse/continuation.npz')
    demo=np.load('data/demo.npy')
    scores={}
    n=0
    for k in bank.files:
        z,b,c,m,s=fit_small(bank[k],demo)
        second=((fut[k].astype('d')-m)/s).reshape(B,2,3,8)
        branches=decisions(z,second,b,c)
        x=(z-c)@b;extra=(second-c)@b
        for name in locked.files:
            if not name.endswith('__'+k):continue
            for choices in locked[name]:
                for j in range(2):
                    a=choices[:,j]
                    got=replay(x[:,:,j],extra[:,:,:,j],a)
                    assert np.allclose(got,branches[np.arange(B),j,a],atol=1e-10)
                    n+=len(a)
        scores[k]=branches
    print('checked selected measurements',n)
    np.savez('reuse/branches.npz',**scores)
    theta=np.load('reuse/params.npy').reshape(-1,4)
    np.save('reuse/held.npy',run(theta).reshape(B,2,2))
    print('outcomes measured',len(theta))
if __name__=='__main__':main()
