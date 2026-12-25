from pathlib import Path
import hashlib,zipfile,re
root=Path(__file__).resolve().parent
base=root.parent.parent
files=[base/'outputs/07Q-一位记忆能留下什么反证.md']+[x for x in sorted(root.rglob('*')) if x.is_file() and x.suffix in ('.md','.py','.csv','.txt')]
def sha(b):return hashlib.sha256(b).hexdigest()
links=0
for f in files:
    if f.suffix=='.md':
        for sub in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            assert (f.parent/sub).resolve() in files,sub
            links+=1
dest=base/'outputs/07q-evidence.zip'
names={x.relative_to(base).as_posix():sha(x.read_bytes()) for x in files}
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=4)as z:
    for n in names:z.write(base/n,n)
    z.writestr('SHA256SUMS.txt',''.join(h+'  '+n+'\n' for n,h in names.items()))
with zipfile.ZipFile(dest)as z:
    for p,h in names.items():assert sha(z.read(p))==h
print('verified files',len(files),'links',links,'bytes',dest.stat().st_size,'SHA256',sha(dest.read_bytes()))
