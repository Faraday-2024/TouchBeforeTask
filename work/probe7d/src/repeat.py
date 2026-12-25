"""Reproduce from the supplied raw bank in a fresh directory, no precomputed inputs."""
from pathlib import Path
import os,sys,shutil,subprocess,tempfile,hashlib
here=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def repeat():
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
    with tempfile.TemporaryDirectory(dir=here,prefix='fresh-') as tmp:
        results=Path(tmp)/'results'
        results.mkdir()
        shutil.copyfile(here/'results'/'bank.csv',results/'bank.csv')
        for stage in ['trial','stats7d','placebo','strength','audit7d']:
            subprocess.run([sys.executable,'-B','-u',str(here/'src'/(stage+'.py'))],cwd=tmp,check=True)
        files={p.name for p in results.glob('*.csv')}
        assert files=={p.name for p in (here/'results').glob('*.csv')}
        changed=[f for f in files if digest(results/f)!=digest(here/'results'/f)]
        print('Compared',len(files)-1,'computed CSV files. Non-identical:',changed,flush=True)
        assert not changed
if __name__=='__main__':repeat()
