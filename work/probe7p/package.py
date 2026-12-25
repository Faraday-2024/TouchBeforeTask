"""Package and independently reopen all materials in their intended hierarchy."""
import re,os,sys,hashlib,subprocess,zipfile,tempfile
from pathlib import Path
home=Path(__file__).resolve().parent
base=home.parent.parent
out=base/'outputs'
dest=out/'07p-evidence.zip'
files=[out/'07P-停下以后凭什么再试一次.md',out/'07p-interactive.html']
for f in sorted(home.rglob('*')):
    if not f.is_file() or f.suffix.lower() in {'.pyc','.exe'}:continue
    assert f.suffix in {'.md','.py','.cpp','.hpp','.js','.csv','.txt','.html'}
    files.append(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
local=0; external=0
for p in files:
    if p.suffix=='.md':
        for loc in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if loc.startswith('https://'):external+=1;continue
            assert (p.parent/loc).resolve() in files,(p,loc)
            local+=1
print('Links',local,'local',external,'public papers')
logs=(home/'logs/replay.txt').read_text(encoding='utf8')
matched=0
for p in files:
    if p.suffix=='.csv' and p.name!='calibration.csv':
        assert sha(p) in logs,p
        matched+=1
assert matched==34
print('byte matches',matched)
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
    wd=extracted/'work'/'probe7p'
    for cmd in [[sys.executable,'-B','view.py'],['node','check_view.js'],[sys.executable,'-B','audit.py']]:
        subprocess.run(cmd,cwd=wd,check=True)
    assert sha(extracted/'outputs'/'07p-interactive.html')==sha(out/'07p-interactive.html')
print(len(files),'files plus manifest',dest.stat().st_size,'bytes',sha(dest))
