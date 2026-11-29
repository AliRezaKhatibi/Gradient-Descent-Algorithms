"""Measured backend selection plus transparent, diagnostic optimizer advice."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from .core import Optimizer, native_available
from .advanced import VECTOR_METHODS


def hardware():
    import os
    import platform
    import importlib.util
    from . import core
    native=core._native
    info=dict(cpu=platform.machine(),platform=platform.system(),logical_cores=os.cpu_count(),
              native=native_available(),simd=native.simd_features() if hasattr(native,"simd_features") else ["scalar"],
              native_threads=native.native_threads() if hasattr(native,"native_threads") else None)
    try:
        import psutil
        info["ram_bytes"]=psutil.virtual_memory().total
    except ImportError: info["ram_bytes"]=None
    if importlib.util.find_spec("torch") is not None:
        import torch
        info["cuda"]=torch.cuda.is_available()
        info["gpu"]=torch.cuda.get_device_name() if info["cuda"] else None
    else: info.update(cuda=False,gpu=None)
    return info


@lru_cache(maxsize=128)
def _measure(method,dimension,dtype):
    if dimension<1: raise ValueError("invalid dimension")
    x=np.linspace(-1,1,dimension,dtype=dtype); g=x.copy()
    choices=["numpy"]+["rust"]*(native_available() and method not in VECTOR_METHODS)
    times={}; results={}
    for b in choices:
        durations=[]
        for _ in range(3):
            o=Optimizer(x,method,backend=b,compact=method in {"gd","sgd","mini_batch"})
            o.step(g)
            t=perf_counter()
            for __ in range(12): o.step(g)
            durations.append((perf_counter()-t)/12)
        times[b]=float(np.median(durations)); results[b]=o.x.copy()
    if "rust" in results and not np.allclose(results["numpy"],results["rust"],rtol=1e-4,atol=1e-6):
        times.pop("rust")
    return tuple(times.items())


def benchmark_backend(method,dimension,dtype="float64"):
    """Cached, equal-work timing; may be noisy under load."""
    times=dict(_measure(method,int(dimension),np.dtype(dtype).name))
    return dict(backend=min(times,key=times.get),seconds=times)


def advise(grad,x,hess=None,*,sparse=False,stochastic=False,measure=False):
    x=np.asarray(x,dtype=float)
    g=np.asarray(grad(x))
    if x.ndim!=1 or g.shape!=x.shape or not np.isfinite(g).all(): raise ValueError("bad gradient")
    method="adam" if stochastic else "momentum"
    lr=.001 if stochastic else .01
    rationale=["Stochastic gradients benefit from adaptive moments." if stochastic else "Momentum is a baseline for a smooth objective."]
    if sparse:
        method="sparse_lsmr"; rationale=["For sparse linear least squares, use LSMR."]
    elif hess is not None and x.size<=128:
        h=np.asarray(hess(x),dtype=float)
        if h.shape!=(x.size,x.size): raise ValueError("Hessian shape mismatch")
        eig=np.linalg.eigvalsh((h+h.T)/2)
        if np.all(eig>0):
            lr=.8/max(eig)
            method="gd" if eig.max()/eig.min()<10 else "bfgs"
            rationale=["Local positive curvature measured; step suggested from largest eigenvalue. Not a global guarantee."]
        elif eig.min()<0: rationale.append("Negative local curvature: avoid treating a stationary point as a minimum.")
    backend=benchmark_backend(method,x.size,x.dtype.name)["backend"] if measure and method not in {"sparse_lsmr","bfgs"} else "auto"
    return dict(method=method,learning_rate=float(lr),backend=backend,gradient_norm=float(np.linalg.norm(g)),rationale=rationale)
