"""Record SIMD throughput, compact state and all benchmark instances."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from optimization_lab import Optimizer,minimize,native_available
from optimization_lab.suite import SUITE
from optimization_lab.advisor import hardware


def run(directory,steps=100):
    p=Path(directory); p.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,f in SUITE.items():
        if name=="saddle": continue
        for seed in (42,43,44):
            x=np.random.default_rng(seed).uniform(-1,1,2)
            for method in ("gd","adam","adabelief","yogi"):
                r=minimize(f.fun,f.grad,x,method=method,lr=.0001,steps=steps)
                rows.append(dict(objective=name,seed=seed,method=method,loss=r.losses[-1],
                                 steps=r.steps,gradient_evaluations=r.gradient_evaluations,status=r.status))
    def write(name,rows):
        with (p/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
    write("objectives.csv",rows)
    info=hardware()
    rows=[]
    for dtype in ("float32","float64"):
        for size in (4096,262144):
            x=np.linspace(-1,1,size,dtype=dtype); g=x.copy()
            cases=[("numpy","auto")]+[("rust",simd) for simd in info["simd"] if native_available()]
            for backend,isa in cases:
                durations=[]
                for _ in range(3):
                    opt=Optimizer(x,"gd",backend=backend,isa=isa,compact=True)
                    for i in range(5): opt.step(g)
                    t=perf_counter()
                    for i in range(100): opt.step(g)
                    durations.append((perf_counter()-t)/100)
                rows.append(dict(dtype=dtype,size=size,backend=backend,isa=isa,
                                 seconds_per_step=float(np.median(durations)),state_bytes=opt.x.nbytes))
    write("simd.csv",rows)
    (p/"environment.json").write_text(json.dumps(dict(info=info,python=platform.python_version(),
            numpy=np.__version__,objective_steps=steps),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output",default="results/local"); p.add_argument("--steps",type=int,default=100)
    a=p.parse_args(); run(a.output,a.steps)
