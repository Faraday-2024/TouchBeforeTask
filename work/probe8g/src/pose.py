"""Independent retrieval of the exact same sampled rows of TCPPose. Offline preparation only."""
from numeric import read_numbers
from shared import *
import sys,zlib
def main():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../probe8f/data/ranges')
    m=meta()[0];s=[]
    with np.load('data/real.npz')as z:
        ids=z['index'];w=z['wrench']
    for j,r in enumerate(m):
        b=zlib.decompress((root/('%04d.deflate'%int(r['idx']))).read_bytes(),-15)
        assert zlib.crc32(b)==int(r['crc']) and hashlib.sha256(b).hexdigest()==r['sha256']
        y=read_numbers(b)
        assert np.array_equal(y['raw_wrench'][ids[j]],w[j])
        v=y['TCPPose'][ids[j,:64]]
        assert v.shape==(64,6) and np.isfinite(v).all()
        s.append(v)
    assert len(s)==480
    with open('data/pose.npz','xb')as f:np.savez_compressed(f,pose=np.stack(s))
    print('PASS aligned TCPPose first 64 rows only. CRC and original members verified',len(s),hashlib.sha256(Path('data/pose.npz').read_bytes()).hexdigest())
if __name__=='__main__':main()
