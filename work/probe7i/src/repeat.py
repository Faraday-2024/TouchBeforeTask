"""Re-run in a fresh working directory with two input tables, compare all archived outputs."""
from pathlib import Path
import os,sys,hashlib,shutil,tempfile,subprocess
here=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
    with tempfile.TemporaryDirectory(prefix='repeat-',dir=here) as tmp:
        results=Path(tmp)/'results'
        results.mkdir()
        inputs={'bank.csv','frozen.csv'}
        for f in inputs:shutil.copyfile(here/'results'/f,results/f)
        for stage in ['fork9','loop9','recovery9','score9']:
            subprocess.run([sys.executable,'-B','-u',str(here/'src'/(stage+'.py'))],cwd=tmp,check=True)
            for f in sorted(results.glob('*.csv')):
                if f.name in inputs:continue
                assert digest(f)==digest(here/'results'/f.name),f.name
            print('Verified',stage,len(list(results.glob('*.csv')))-2,'tables so far',flush=True)
        files={f.name for f in results.glob('*.csv')}
        assert len(files-inputs)==12 and files=={f.name for f in (here/'results').glob('*.csv')}
        print('Matched 12 computed CSV files with SHA-256.',flush=True)
if __name__=='__main__':main()
