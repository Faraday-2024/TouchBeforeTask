"""One shake, two questions. Reanalyse Tatiya et al. (arXiv:2209.06890).

Python 3.10+ and NumPy 2.x. Run: python shake_memory.py
Original public features (about 8.3 MB) are cached under ./data, not redistributed.
The cache follows the authors' directory structure. Verify each frozen file
before decoding it. No source code from the upstream repository is run.
"""
from __future__ import annotations
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import argparse
import csv
import hashlib
import io
import pickle
import platform
from pathlib import Path
from urllib.request import urlopen
import numpy as np

REPO = "https://raw.githubusercontent.com/gtatiya/Implicit-Knowledge-Transfer/612cbf9dad6e67627e5596c6242993fdd9ef8fde/"
FILES = ("dataset_discretized.bin", "dataset_metadata_discretized.bin")
DIGESTS = {
    "Baxter": ("ed79313784178fc8ea7026ed142e9fe60a83ac7d97b1ec504965b6f913377784",
               "4d78263d7f686fa4dcec4e183095be79de1c2c1f9a388dc60f711aec2c2c70a1"),
    "UR5": ("6623dab83862b5ad3762458ae5a60cf7aed895510364040a25be088497b32a8b",
            "0902e789ff56dfbba479e6bd6e1c4f7a5439fd369d4d962d076e085e4b9e6570"),
}
TASKS = ("weight", "content")
MODES = ("audio", "effort", "force")
BUDGETS = (2, 4, 7, 16)
N_REPEAT = 5

class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy.core.multiarray" and name == "_reconstruct":
            from numpy import _core as core
            return core.multiarray._reconstruct
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        raise pickle.UnpicklingError((module, name))

def load_robot(cache, robot):
    objs = []
    for filename, digest in zip(FILES, DIGESTS[robot]):
        part = f"data/{robot}_Dataset/3_Binary/{filename}"
        path = cache / part
        if path.is_file():
            raw = path.read_bytes()
        else:
            with urlopen(REPO + part, timeout=120) as stream:
                raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected file hash: {path}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw)
        objs.append(ArraysOnly(io.BytesIO(raw)).load())
    data, meta = objs
    # Same sorted IDs as get_objects_labels in the original constants.py.
    names = sorted(meta["grasp"]["objects"])
    ids = [i for i, s in enumerate(names) if "-empty-" not in s]
    kept = np.array([names[i] for i in ids])
    color, content, weight = np.array([s.split("-") for s in kept]).T
    assert len(names) == 95 and len(kept) == 90
    assert [len(set(t)) for t in (color, content, weight)] == [5, 6, 3]
    assert len(set(zip(color, content, weight))) == 90
    def block(behavior, mode):
        x = np.array([data[behavior][mode][i][0] for i in ids], dtype=float)
        assert x.shape[:2] == (90, N_REPEAT) and np.isfinite(x).all()
        return x.reshape(len(kept) * N_REPEAT, -1)
    features = {m: block("shake", m) for m in MODES}
    features["look"] = block("look", "camera_rgb_image_raw")
    labels = {k: np.repeat(v, N_REPEAT) for k,v in
              dict(obj=kept, color=color, content=content, weight=weight).items()}
    return features, labels

def normalize(x, train):
    mu, sd = x[train].mean(0), x[train].std(0)
    return (x - mu) / np.where(sd > 1e-9, sd, 1)

def other_trials(x):
    """For each TRAINING row predict mean of 4 OTHER trials of the same object."""
    z = x.reshape(-1, N_REPEAT, x.shape[1])
    return ((z.sum(1, keepdims=True) - z) / (N_REPEAT - 1)).reshape(x.shape)

def eigvecs(m):
    return np.linalg.eigh(m)[1][:, ::-1]

def compress(x, train, penalty, targets, rng):
    # X includes both training and test inputs; encoders fit only on training rows.
    a = x[train]
    n, d = a.shape
    scatter = a.T @ a
    yield "full", x
    basis = eigvecs(scatter)
    for k in BUDGETS:
        yield f"pca{k}", x @ basis[:, :k]
    # Reduced-rank ridge. For centered target Y, W=(A'A+n*penalty*I)^(-1)A'Y.
    # Columns of V are leading eigenvectors of Y'AW. Store xWV, not Y.
    op = np.linalg.solve(scatter + penalty*n*np.eye(d), a.T)
    repeat = other_trials(a)
    # Negative control: entire target blocks moved among training objects.
    shuffled = repeat.reshape(-1, N_REPEAT, d)[rng.permutation(n//N_REPEAT)].reshape(n, d)
    for name, target in (("repeat", repeat), ("shuffle", shuffled)):
        w = op @ target
        v = eigvecs((target.T @ a) @ w)
        for k in BUDGETS:
            yield f"{name}{k}", x @ (w @ v[:, :k])
    # Exploratory variant. Same sensor input, costs seven coordinates in total.
    # Reserve separate subspaces for predicting sound and mechanical feedback.
    parts = []
    for y in (repeat[:, :100], repeat[:, 100:]):
        w = op @ y
        parts.append(x @ (w @ eigvecs((y.T @ a) @ w)[:, :6]))
    for audio in range(1,7):
        yield f"split{audio}a{7-audio}m", np.column_stack((parts[0][:,:audio], parts[1][:,:7-audio]))
    # Strong supervised references, trained on the two given label sets.
    # The centered one-hot targets have ranks 2 and 5. Joint rank is 7.
    heads = [t[train] - t[train].mean(0) for t in targets]
    for name, y, k in (("weight_only2", heads[0], 2), ("content_only5", heads[1], 5),
                       ("joint7", np.column_stack(heads), 7)):
        w = op @ y
        yield name, x @ (w @ eigvecs((y.T @ a) @ w)[:, :k])

def predict(z, train, targets, penalty):
    # One linear ridge readout per task, same settings for all encoders.
    z = normalize(z, train)
    x = z[train]
    y = np.column_stack(targets)[train]
    coef = np.linalg.solve(x.T @ x + len(x)*penalty*np.eye(x.shape[1]),
                           x.T @ (y-y.mean(0)))
    scores = z[~train] @ coef + y.mean(0)
    return [a.argmax(1) for a in np.split(scores, [targets[0].shape[1]], axis=1)]

def extra_scores(z, train, x, targets, penalty, mass):
    """Diagnostics only. The same frozen code is used as in linear classification.
    New test repeats are used as evaluation targets only, never for fitting.
    """
    z = normalize(z, train)
    a, b = z[train], z[~train]
    n = len(a)
    y = other_trials(x[train])
    test = other_trials(x[~train])
    coef = np.linalg.solve(a.T @ a + n*penalty*np.eye(a.shape[1]), a.T @ y)
    err = np.sum((test - b @ coef)**2)
    null = np.sum((test - y.mean(0))**2)
    # Diagnostic nonlinear classifier with a fixed train-median RBF kernel.
    def dist2(u, v):
        return np.maximum((u*u).sum(1)[:,None]+(v*v).sum(1)-2*u@v.T, 0)
    aa = dist2(a, a)
    scale = max(np.median(aa[np.triu_indices(n,1)]),1e-9)
    labels = np.column_stack(targets)[train]
    prior = labels.mean(0)
    w = np.linalg.solve(np.exp(-aa/scale) + 0.01*n*np.eye(n), labels-prior)
    scores = np.exp(-dist2(b,a)/scale) @ w + prior
    correct = [(p.argmax(1)==y[~train].argmax(1)).astype(int)
               for p,y in zip(np.split(scores, [3], axis=1),targets)]
    # Separate check for a known ordering of weight classes. Predict a scalar,
    # then round to the nearest of the three nominal masses.
    levels = np.array([50.,100.,150.])
    avg = mass[train].mean()
    beta = np.linalg.solve(a.T @ a + n*penalty*np.eye(a.shape[1]), a.T @ (mass[train]-avg))
    ordinal = levels[abs((b @ beta + avg)[:,None]-levels).argmin(1)]
    return err, null, *correct, (ordinal == mass[~train]).astype(int)

def retry_test(robot, z, train, targets, penalty, mass, lab, group):
    """Offline comparison. Each batch has one query per object, 4/18 get a retry.
    Average correctness over the four possible *single* retries, not an ensemble.
    The rule deciding which ones to retry uses only initial score margins.
    """
    z = normalize(z,train)
    a, b = z[train], z[~train]
    assert b.shape == (90,7)
    op = np.linalg.solve(a.T @ a + len(a)*penalty*np.eye(a.shape[1]), a.T)
    y = np.column_stack((mass,targets[1]))
    center = y[train].mean(0)
    fit = b @ (op @ (y[train]-center)) + center
    pred = fit.reshape(18,5,7)
    ids = lab["obj"][~train].reshape(18,5)
    assert np.all(ids == ids[:,[0]])
    levels = np.array([50.,100.,150.])
    def outcome(s):
        return (levels[abs(s[:,:,0:1]-levels).argmin(2)] == mass[~train].reshape(18,5),
                s[:,:,1:].argmax(2) == targets[1][~train].argmax(1).reshape(18,5))
    first = outcome(pred)
    margin_w = np.minimum(abs(pred[:,:,0]-75), abs(pred[:,:,0]-125))
    sorted_c = np.sort(pred[:,:,1:], axis=2)
    margins = (margin_w, sorted_c[:,:,-1]-sorted_c[:,:,-2])
    decisions = []
    for m in margins:
        ordered = np.argsort(m,axis=0,kind="stable")
        assert (np.sort(m,axis=0)[3]<np.sort(m,axis=0)[4]).all()
        decisions.append(np.argsort(ordered,axis=0)<4)
    out = []
    for offset in (1,2,3,4):
        again = outcome(0.5*(pred + np.roll(pred,-offset,axis=1)))
        for k, task in enumerate(TASKS):
            for i in range(18):
                for j in range(5):
                    out.append((robot,task,group,ids[i,j],j,(j+offset)%5,int(decisions[k][i,j]),
                                int(first[k][i,j]),int(again[k][i,j])))
    return out

def summarise_retry(rows, dest, seed):
    save(dest/"retry_pairs.csv", "robot task group object trial retry_trial selected hit hit2",rows)
    rng = np.random.default_rng(seed)
    result = []
    for robot in DIGESTS:
        for task in TASKS:
            block = sorted((obj,t,t2,sel,h,h2) for r,k,g,obj,t,t2,sel,h,h2 in rows
                           if r==robot and k==task)
            assert len(block)==90*5*4
            sel,h,h2 = np.array([s[3:] for s in block],float).T
            frac = 4/18
            assert np.isclose(sel.mean(),frac)
            for subset,mask in (("all_pairs",np.ones(len(block),bool)),
                                ("trial0_to_1",np.array([t==0 and u==1 for _,t,u,*_ in block]))):
                baseline = h[mask]
                always = h2[mask]
                rand = baseline + frac*(always-baseline)
                chosen = baseline + sel[mask]*(always-baseline)
                assert np.isclose(sel[mask].mean(),frac)
                diff = (chosen-rand).reshape(90,-1).mean(1)*100
                boot = rng.integers(90,size=(10000,90))
                lo,hi = np.percentile(diff[boot].mean(1),[2.5,97.5])
                plus = np.maximum(chosen-baseline,0).sum()/len(baseline)*90
                minus = np.maximum(baseline-chosen,0).sum()/len(baseline)*90
                result.append((robot,task,subset,*np.round([baseline.mean()*100, always.mean()*100,
                    rand.mean()*100, chosen.mean()*100, diff.mean(), lo, hi, plus, minus],3)))
    save(dest/"retry.csv","robot task subset once_pct always_pct random_pct uncertain_pct delta_pp lo_pp hi_pp fixed_per90 spoiled_per90",result)

def evaluate(robot, cache, penalty, seed):
    f, lab = load_robot(cache, robot)
    labels = [np.unique(lab[key], return_inverse=True) for key in TASKS]
    targets = [np.eye(len(v))[ix] for v, ix in labels]
    rng = np.random.default_rng(seed)
    mass = np.array([float(s[:-1]) for s in lab["weight"]])
    out = []
    diagnostics = {}
    retries = []
    # Same-colour objects stay together in the main split. Harder shift:
    # new contents for predicting weight, new weights for predicting contents.
    for grouping in ("color", "content", "weight"):
        for group in np.unique(lab[grouping]):
            train = lab[grouping] != group
            assert not (set(lab["obj"][train]) & set(lab["obj"][~train]))
            test_ids = np.flatnonzero(~train)
            xs = {k:normalize(x, train) for k,x in f.items()}
            mech = np.column_stack((xs["effort"],xs["force"]))
            x = np.column_stack((xs["audio"], mech))
            alternatives = [("rgb_hist", xs["look"]), ("audio", xs["audio"]), ("mechanical", mech)]
            for method, z in alternatives + list(compress(x, train, penalty, targets, rng)):
                predictions = predict(z, train, targets, penalty)
                if grouping=="color" and method=="repeat7":
                    retries.extend(retry_test(robot,z,train,targets,penalty,mass,lab,group))
                if grouping == "color" or method in {"full","repeat7","joint7","pca7","repeat2","repeat16"}:
                    err, null, w, c, o = extra_scores(z,train,x,targets,penalty,mass)
                    diagnostics.setdefault((grouping, method), np.zeros(9))
                    diag = np.array([err, null, w.sum(), c.sum(), o.sum(), len(w),
                                     w[::5].sum(), c[::5].sum(), o[::5].sum()])
                    diagnostics[grouping, method] += diag
                for task, (classes, truth), pred in zip(TASKS, labels, predictions):
                    if task == grouping:
                        continue
                    for i, value in zip(test_ids, pred):
                        out.append((robot, grouping, group, method, z.shape[1], task,
                                    lab["obj"][i], i%N_REPEAT, classes[truth[i]], classes[value],
                                    int(truth[i] == value)))
    checks = []
    for (grouping,k),(err,null,w,c,o,n,w0,c0,o0) in diagnostics.items():
        assert n == 450
        def pct(hits, key, first=False):
            return "" if grouping==key else round(hits/n*100*(5 if first else 1), 3)
        checks.append((robot,grouping,k,round(1-err/null,5),pct(w,"weight"),pct(c,"content"),
                       pct(o,"weight"),pct(w0,"weight",True),pct(c0,"content",True),pct(o0,"weight",True)))
    return out, checks, retries

def save(path, head, rows):
    with path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(head.split())
        writer.writerows(rows)

def summarise(rows, dest, seed):
    buckets = {}
    for robot, split, group, method, d, task, obj, trial, truth, pred, hit in rows:
        buckets.setdefault((robot,split,task,method),{}).setdefault(obj,[]).append(hit)
    accuracies = {}
    result = []
    for key, objects in buckets.items():
        assert len(objects) == 90 and all(len(v)==5 for v in objects.values())
        a = np.array([objects[name] for name in sorted(objects)])
        accuracies[key] = a.mean(axis=1)
        result.append((*key, a.sum(), a.size, round(a.mean()*100, 3), round(a[:,0].mean()*100, 3)))
    save(dest/"scores.csv", "robot split task method correct n accuracy_pct trial0_pct", result)
    # Paired object bootstrap, shared resampling indices for all methods.
    # Conditional on fitted out-of-fold predictions, no retraining.
    samples = np.random.default_rng(seed).integers(90,size=(10000,90))
    comparisons = []
    for robot, split, task in sorted(set(k[:3] for k in buckets)):
        def score(method):
            return accuracies[(robot, split, task, method)]
        for name, ref in (("mechanical","audio"),("repeat7","pca7"),
                          ("repeat7","shuffle7"),("repeat7","full"),("joint7","repeat7"),
                          ("joint7","full"),("full","rgb_hist")):
            a = (score(name)-score(ref))*100
            lo, hi = np.percentile(a[samples].mean(1), [2.5,97.5])
            comparisons.append((robot, split, task, name, ref, *np.round([a.mean(),lo,hi],3)))
    save(dest/"contrasts.csv", "robot split task method ref delta_pp lo_pp hi_pp", comparisons)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--penalty",type=float,default=0.1)
    parser.add_argument("--seed",type=int,default=20261224)
    args = parser.parse_args()
    assert args.penalty>0
    print("Python",platform.python_version(),"NumPy",np.__version__,"ridge",args.penalty,"seed",args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    rows, diagnostics, retries = [], [], []
    for name in DIGESTS:
        results, checks, pairs = evaluate(name, args.cache, args.penalty, args.seed)
        rows.extend(results)
        diagnostics.extend(checks)
        retries.extend(pairs)
    summarise_retry(retries,args.out,args.seed)
    save(args.out/"diagnostics.csv", "robot split method predictive_r2 rbf_weight_pct rbf_content_pct ordered_weight_pct rbf_weight0_pct rbf_content0_pct ordered_weight0_pct", diagnostics)
    save(args.out/"predictions.csv", "robot split group method dim task object trial actual predicted hit", rows)
    summarise(rows,args.out,args.seed)
    print("Done:", args.out.resolve())

if __name__ == "__main__":
    main()
