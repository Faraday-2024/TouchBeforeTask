"""Verified numeric feature loader from phase 02. Use NumPy 2.x."""
import pickle, io, hashlib
from urllib.request import urlopen
import numpy as np
REPO="https://raw.githubusercontent.com/gtatiya/Implicit-Knowledge-Transfer/612cbf9dad6e67627e5596c6242993fdd9ef8fde/"
FILES=("dataset_discretized.bin","dataset_metadata_discretized.bin")
HASHES={
    "Baxter": ("ed79313784178fc8ea7026ed142e9fe60a83ac7d97b1ec504965b6f913377784",
               "4d78263d7f686fa4dcec4e183095be79de1c2c1f9a388dc60f711aec2c2c70a1"),
    "UR5": ("6623dab83862b5ad3762458ae5a60cf7aed895510364040a25be088497b32a8b",
            "0902e789ff56dfbba479e6bd6e1c4f7a5439fd369d4d962d076e085e4b9e6570")}
OTHER=("grasp","pick","lower","push")
TASKS=(("hold","force"),("drop","audio"))
MODES=("audio","effort","force")
BUDGETS=(2,4,7,16)

class DataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        if module=="numpy.core.multiarray" and name=="_reconstruct":
            from numpy import _core
            return _core.multiarray._reconstruct
        if module=="numpy" and name in ("dtype","ndarray"):
            return getattr(np,name)
        raise pickle.UnpicklingError((module,name))

def load(cache,robot):
    tmp=[]
    for f,expected in zip(FILES,HASHES[robot]):
        rel=f"data/{robot}_Dataset/3_Binary/{f}"
        p=cache/rel
        if p.exists():
            b=p.read_bytes()
        else:
            with urlopen(REPO+rel,timeout=120) as s:
                b=s.read()
        if hashlib.sha256(b).hexdigest()!=expected:
            raise ValueError(f"Digest mismatch for {rel}")
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b)
        tmp.append(DataOnly(io.BytesIO(b)).load())
    data,meta=tmp
    names=sorted(meta["grasp"]["objects"])
    keep=[i for i,name in enumerate(names) if "-empty-" not in name]
    obj=np.array([names[i] for i in keep])
    color,content,weight=np.array([n.split("-") for n in obj]).T
    gram=np.array([int(w[:-1]) for w in weight])
    c=np.unique(content,return_inverse=True)[1]
    w=np.unique(gram,return_inverse=True)[1]
    assert len(names)==95 and len(obj)==90 and len(set(zip(color,c,w)))==90
    assert len(set(zip(c,w)))==18
    arr={}
    for act in ("shake",*OTHER,"hold","drop"):
        assert sorted(meta[act]["objects"])==names
        assert set(meta[act]["trials"])=={f"trial-{i}" for i in range(5)}
        for mode in MODES:
            x=np.stack([data[act][mode][i][0] for i in keep]).astype(float)
            assert x.shape[:2]==(90,5) and np.isfinite(x).all()
            arr[act,mode]=x
    return obj,color,c,w,arr

def scale(x,train):
    v=x[train]
    mu,sd=v.mean((0,1)),v.std((0,1))
    return (x-mu)/np.where(sd<1e-9,1.,sd)

