"""Atomic, pickle-free checkpointing of vector optimizer state."""
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from .core import Optimizer
from .advanced import MatrixOptimizer


def save_checkpoint(optimizer,path):
    path=Path(path)
    if isinstance(optimizer,MatrixOptimizer):
        meta=dict(version=1,kind="matrix",method=optimizer.method,t=optimizer.t,lr=optimizer.lr,
                  beta=optimizer.beta,eps=optimizer.eps,rho=optimizer.rho)
        arrays={name:getattr(optimizer,name) for name in ("x","m","row","col","left","right") if getattr(optimizer,name) is not None}
    else:
        meta=dict(version=1,kind="vector",method=optimizer.method,t=optimizer.t,lr=optimizer.lr,
                  beta1=optimizer.b1,beta2=optimizer.b2,eps=optimizer.eps,
                  weight_decay=optimizer.wd,compact=optimizer.compact,isa=optimizer.isa)
        arrays={name:getattr(optimizer,name) for name in ("x","m","v","u")}
    fd,tmp=tempfile.mkstemp(prefix=".checkpoint-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            np.savez(f,meta=np.array(json.dumps(meta)),**arrays)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def load_checkpoint(path,backend="auto"):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(data["meta"].item())
        if meta.pop("version")!=1: raise ValueError("unknown checkpoint format")
        t=meta.pop("t")
        if not isinstance(t,int) or t<0: raise ValueError("bad step count")
        kind=meta.pop("kind","vector")
        if kind=="matrix":
            o=MatrixOptimizer(data["x"],**meta)
            names=[n for n in ("m","row","col","left","right") if getattr(o,n) is not None]
        elif kind=="vector":
            o=Optimizer(data["x"],backend=backend,**meta)
            names=("m","v","u")
        else: raise ValueError("unknown checkpoint kind")
        for name in names:
            a=data[name]
            target=getattr(o,name)
            if a.shape!=target.shape or a.dtype!=target.dtype or not np.isfinite(a).all():
                raise ValueError("invalid state")
            target[:]=a
        o.t=t
        return o
