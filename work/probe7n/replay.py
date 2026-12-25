"""Recompile and rerun inside a fresh directory without touching saved results."""
import os,sys,subprocess,shutil,hashlib,time,platform
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
os.chdir(root)
for v in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
import numpy
def log(*text):print(datetime.now().astimezone().isoformat(timespec='seconds'),*text,flush=True)
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
log(platform.platform(),sys.version,numpy.__version__,shutil.which('g++'))
print(subprocess.check_output(['g++','--version']).decode(errors='replace').splitlines()[0])
with TemporaryDirectory(prefix='check-',dir=root) as path:
    p=Path(path)
    shutil.copytree('src',p/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (p/'results').mkdir()
    shutil.copyfile('results/calibration.csv',p/'results/calibration.csv')
    def go(*args):
        subprocess.run(args,cwd=p,check=True,stdout=subprocess.DEVNULL)
    for name in ('main','cross','marginal','price','stop','verify','reopen','analysis.py','cross_stats.py','one_stats.py','price_stats.py','stop_stats.py','endpoint.py','check.py','reopen_stats.py'):
        log('starting',name)
        if name.endswith('.py'):go(sys.executable,'-B','src/'+name)
        else:
            go('g++','-Wall','-Wextra','-std=c++17','-O3','src/'+name+'.cpp','-o',name+'.exe')
            go(str(p/(name+'.exe')))
        for x in sorted((p/'results').glob('*.csv')):
            if x.name in ('calibration.csv',):continue
            if not hasattr(go,'matched'):go.matched=set()
            if x.name in go.matched:continue
            expected=root/'results'/x.name
            if not expected.is_file() or sha(x)!=sha(expected):raise ValueError('mismatch: '+x.name)
            log('MATCH',x.name,sha(x))
            go.matched.add(x.name)
    assert go.matched=={x.name for x in Path('results').glob('*.csv') if x.name!='calibration.csv'}
    log('verified',len(go.matched),'generated CSV files')

