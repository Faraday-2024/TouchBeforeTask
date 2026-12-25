"""Package and independently reopen all materials in their intended hierarchy."""
import os,sys,hashlib,subprocess,zipfile,tempfile
from pathlib import Path
home=Path(__file__).resolve().parent
base=home.parent.parent
out=base/'outputs'
dest=out/'07n-evidence.zip'
files=[out/'07N-它学到的是恢复时间还是检查习惯.md',out/'07n-interactive.html']
for f in sorted(home.rglob('*')):
    if not f.is_file() or f.suffix.lower() in {'.pyc','.exe'}:continue
    assert f.suffix in {'.md','.py','.cpp','.hpp','.js','.csv','.txt','.html'}
    files.append(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=''.join(sha(f)+'  '+f.relative_to(base).as_posix()+'\n' for f in files)
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in files:z.write(f,f.relative_to(base).as_posix())
    z.writestr('SHA256SUMS.txt',manifest.encode())
with tempfile.TemporaryDirectory(dir=home,prefix='unpack-')as folder:
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(folder)
    extracted=Path(folder)
    for row in (extracted/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,p=row.split('  ',1)
        assert sha(extracted/p)==h
    wd=extracted/'work'/'probe7n'
    for cmd in [[sys.executable,'-B','view.py'],['node','check_view.js'],[sys.executable,'-B','audit.py']]:
        subprocess.run(cmd,cwd=wd,check=True)
print(len(files),'files plus manifest',dest.stat().st_size,'bytes',sha(dest))
