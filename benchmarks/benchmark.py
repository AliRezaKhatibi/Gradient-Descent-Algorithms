"""Reproducible update throughput and objective benchmarks; no universal ranking."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from optimization_lab import Optimizer, minimize, native_available
from optimization_lab.functions import FUNCTIONS


def run(output, quick=False):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    backends=["numpy"]+["rust"]*native_available()
    rows=[]
    for dtype in (np.float32,np.float64):
        for n in (128,4096,262144):
            x=np.linspace(-1,1,n,dtype=dtype); g=x.copy()
            for method in ("gd","adam","rmsprop"):
                for backend in backends:
                    times=[]
                    updates=30 if quick else 200
                    for _ in range(3):
                        o=Optimizer(x,method,backend=backend)
                        for i in range(5): o.step(g)
                        t=perf_counter()
                        for i in range(updates): o.step(g)
                        times.append((perf_counter()-t)/updates)
                    rows.append(dict(dtype=np.dtype(dtype).name,size=n,method=method,backend=backend,
                                     seconds_per_step=float(np.median(times)),state_bytes=o.x.nbytes*4))
    write(output/"throughput.csv",rows)
    rows=[]
    for name,f in FUNCTIONS.items():
        if name=="saddle": continue
        for seed in (42,43,44):
            x=np.random.default_rng(seed).uniform(-1,1,2)
            for method in ("gd","momentum","adam","adamw","rmsprop","lion"):
                t=perf_counter()
                r=minimize(f.fun,f.grad,x,method=method,lr=.0001,steps=200 if quick else 1000)
                rows.append(dict(function=name,seed=seed,method=method,lr=.0001,loss=float(r.losses[-1]),
                                 gradient_evaluations=r.gradient_evaluations,seconds=perf_counter()-t,status=r.status))
    write(output/"objectives.csv",rows)
    (output/"environment.json").write_text(json.dumps(dict(python=platform.python_version(),os=platform.platform(),
      machine=platform.machine(),cpu_count=os.cpu_count(),numpy=np.__version__,native=native_available(),
      rayon_threads=os.environ.get("RAYON_NUM_THREADS"),quick=quick),indent=2))


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--quick",action="store_true")
    p.add_argument("--output",default="results/local"); a=p.parse_args()
    run(a.output,a.quick)
