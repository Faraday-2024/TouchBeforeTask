"""Full independent rerun using the same raw inputs. No precomputed output as input."""
from pathlib import Path
import hashlib,sys,os,tempfile,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
    print(sys.version,flush=True)
    with tempfile.TemporaryDirectory(prefix='fresh-',dir=ROOT) as tmp:
        target=Path(tmp)/'results'
        target.mkdir()
        shutil.copyfile(ROOT/'results'/'bank.csv',target/'bank.csv')
        for stage in ['contexts','analyze','challenge','check']:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'src'/(stage+'.py'))],cwd=tmp,check=True)
        files={p.name for p in target.glob('*.csv')}
        assert files=={p.name for p in (ROOT/'results').glob('*.csv')}
        diff=[f for f in files if digest(target/f)!=digest(ROOT/'results'/f)]
        print('Compared',len(files)-1,'computed CSV files. Non-identical:',diff,flush=True)
        assert not diff
