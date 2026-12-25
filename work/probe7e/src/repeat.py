"""Recreate all outputs without changing any archived results."""
from pathlib import Path
import os,sys,tempfile,hashlib,subprocess,shutil
here=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
    with tempfile.TemporaryDirectory(prefix='recompute-',dir=here) as tmp:
        results=Path(tmp)/'results'
        results.mkdir()
        inputs={'bank.csv','frozen.csv'}
        for name in inputs:shutil.copyfile(here/'results'/name,results/name)
        for stage in ['experiment7e','scoring7e','time7e','freeze7e','audit7e','equivalence']:
            subprocess.run([sys.executable,'-B','-u',str(here/'src'/(stage+'.py'))],cwd=tmp,check=True)
        files={p.name for p in results.glob('*.csv')}
        assert files=={p.name for p in (here/'results').glob('*.csv')}
        changed=[f for f in files-inputs if digest(results/f)!=digest(here/'results'/f)]
        print('Compared',len(files-inputs),'computed CSV files. Non-identical:',changed,flush=True)
        assert not changed
if __name__=='__main__':main()
