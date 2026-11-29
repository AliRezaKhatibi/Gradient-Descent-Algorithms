"""Deterministic, content-aware splits and dataset provenance."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .protocol import digest


def array_hash(x):
    a=np.ascontiguousarray(x)
    if a.dtype.hasobject: raise ValueError("object arrays cannot be fingerprinted")
    h=sha256()
    h.update(str(a.dtype).encode()); h.update(repr(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def content_ids(x):
    return [array_hash(row) for row in x]


def grouped_split(groups,seed,ratios=(.7,.15,.15)):
    """Indivisible groups; approximate ratios. No inference of missing identities."""
    g=np.asarray(groups)
    if g.ndim!=1 or not len(g) or any(not isinstance(v,str) or not v.strip() for v in g):
        raise ValueError("every record needs a nonempty group ID")
    if len(ratios)!=3 or any(r<=0 for r in ratios) or not np.isclose(sum(ratios),1):
        raise ValueError("three positive split ratios summing to one required")
    unique=np.unique(g)
    if len(unique)<3: raise ValueError("need at least three distinct groups")
    rng=np.random.default_rng(seed); shuffled=rng.permutation(unique)
    a=min(max(1,round(len(unique)*ratios[0])),len(unique)-2)
    b=min(max(a+1,round(len(unique)*(ratios[0]+ratios[1]))),len(unique)-1)
    return tuple(np.flatnonzero(np.isin(g,part)) for part in (shuffled[:a],shuffled[a:b],shuffled[b:]))


def merge_groups(group_ids,contents):
    """Union group and exact-content identities before splitting."""
    if len(group_ids)!=len(contents) or any(not isinstance(s,str) or not s.strip() for s in group_ids):
        raise ValueError("missing or invalid group identity")
    parent=list(range(len(contents))); first={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,(group,content) in enumerate(zip(group_ids,contents)):
        for key in (("group",group),("content",content)):
            if key in first: parent[root(i)]=root(first[key])
            else: first[key]=i
    return [str(root(i)) for i in range(len(contents))]


def audit_splits(partitions,group_ids,contents,n):
    if set(partitions)!={"train","validation","test"} or len(group_ids)!=n or len(contents)!=n:
        raise ValueError("split metadata mismatch")
    previous=set(); groups=set(); hashes=set()
    for label in ("train","validation","test"):
        ids=list(partitions[label])
        if not ids or len(ids)!=len(set(ids)) or any(not isinstance(i,(int,np.integer)) or i<0 or i>=n for i in ids):
            raise ValueError("invalid sample indices")
        ix=set(ids); gg={group_ids[i] for i in ix}; hh={contents[i] for i in ix}
        if ix&previous or gg&groups or hh&hashes: raise ValueError("split leakage detected")
        previous|=ix; groups|=gg; hashes|=hh
    return dict(covered=len(previous),excluded=n-len(previous),group_disjoint=True,content_disjoint=True)


@dataclass
class SplitData:
    x: np.ndarray
    y: np.ndarray
    partitions: dict
    manifest: dict
    task: str

    def subset(self,name):
        indices=self.partitions[name]
        return self.x[indices],self.y[indices]


def make_data(x,y,seed,source,task,group_ids=None,official_test=None,normalize=False):
    x=np.asarray(x); y=np.asarray(y)
    if len(x)!=len(y) or len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid dataset")
    if task not in {"classification","regression"}: raise ValueError("invalid task")
    contents=content_ids(x)
    groups=[str(i) for i in range(len(x))] if group_ids is None else list(group_ids)
    components=merge_groups(groups,contents)
    if official_test is None:
        train,val,test=grouped_split(components,seed)
    else:
        test=np.asarray(official_test,dtype=int)
        if not len(test) or len(set(test))!=len(test) or np.any(test<0) or np.any(test>=len(x)):
            raise ValueError("invalid official split")
        held={components[i] for i in test}
        allowed=np.array([i for i,c in enumerate(components) if c not in held])
        if len(allowed)<2: raise ValueError("insufficient non-overlapping training records")
        distinct=np.unique(np.array(components)[allowed])
        if len(distinct)<2: raise ValueError("insufficient training groups")
        distinct=np.random.default_rng(seed).permutation(distinct)
        cut=min(max(1,round(.85*len(distinct))),len(distinct)-1)
        train=allowed[np.isin(np.array(components)[allowed],distinct[:cut])]
        val=allowed[np.isin(np.array(components)[allowed],distinct[cut:])]
    partitions={k:np.asarray(v,dtype=int) for k,v in zip(("train","validation","test"),(train,val,test))}
    audit=audit_splits(partitions,groups,contents,len(x))
    class_counts=None
    if task=="classification":
        if y.ndim!=1 or not np.issubdtype(y.dtype,np.integer) or np.any(y<0):
            raise ValueError("classification labels must be 1-D nonnegative integers")
        classes=set(np.unique(y).tolist())
        if classes!=set(range(len(classes))): raise ValueError("labels must be contiguous from zero")
        class_counts={}
        for name,indices in partitions.items():
            labels,counts=np.unique(y[indices],return_counts=True)
            if set(labels.tolist())!=classes: raise ValueError("split lacks at least one class; revise split or grouping")
            class_counts[name]={str(k):int(v) for k,v in zip(labels,counts)}
    manifest=dict(source=source,split_seed=seed,task=task,raw_x_sha256=array_hash(x),raw_y_sha256=array_hash(y),
                  sample_count=len(x),group_ids=groups,content_sha256=contents,
                  partitions={k:v.tolist() for k,v in partitions.items()},audit=audit,normalization=None,class_counts=class_counts)
    if normalize:
        x=x.astype(np.float32)
        mean=x[train].mean(axis=0); std=x[train].std(axis=0)
        std=np.where(std<1e-7,1.,std)
        x=(x-mean)/std
        manifest["normalization"]={"fit_partition":"train","mean_sha256":array_hash(mean),"std_sha256":array_hash(std)}
    manifest["processed_x_sha256"]=array_hash(x)
    manifest["fingerprint"]=digest(manifest)
    return SplitData(x,y,partitions,manifest,task)
