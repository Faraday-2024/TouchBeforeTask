"""Run all scripts in a fresh, private, single-threaded subdirectory, leaving the archive untouched."""
import os,sys,subprocess,shutil,hashlib,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory(prefix='fresh-',dir=root)as folder:
    new=Path(folder);shutil.copytree(root/'src',new/'src')
    for f in ('audit.py','replicate.py'):shutil.copyfile(root/f,new/f)
    (new/'results').mkdir()
    for name in ('src/value','src/sim','src/stats','src/certificate','src/fleet','src/onebit','src/joint','audit','replicate'):
        subprocess.run([sys.executable,'-B',name+'.py'],cwd=new,check=True)
    oldfiles={x.name for x in (root/'results').glob('*.csv')}
    assert oldfiles=={x.name for x in (new/'results').glob('*.csv')}
    for name in sorted(oldfiles):
        assert digest(root/'results'/name)==digest(new/'results'/name),name
        print('MATCH',name)
