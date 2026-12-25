"""Fresh isolated repeat with byte comparisons. Run from the probe7b root."""
from pathlib import Path
import subprocess,tempfile,sys,shutil,hashlib,os
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[k]='1'
    print(sys.version,flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='recheck_') as tmp:
        dest=Path(tmp)/'results'
        dest.mkdir()
        shutil.copyfile(ROOT/'results/bank.csv',dest/'bank.csv')
        for stage in ['rival','test_channels','evaluate']:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'src'/(stage+'.py'))],cwd=tmp,check=True)
            if stage=='rival':
                assert all(digest(p)==digest(ROOT/'results'/p.name) for p in dest.glob('toy_*.csv'))
                print('Toy checks identical',flush=True)
        fs={p.name for p in dest.glob('*.csv')}
        assert fs=={p.name for p in (ROOT/'results').glob('*.csv')}
        diff=[f for f in fs if digest(dest/f)!=digest(ROOT/'results'/f)]
        print('Compared',len(fs)-1,'computed CSV files. Non-identical:',diff)
        assert not diff
if __name__=='__main__':
    main()
