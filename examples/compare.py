"""Compare first-order paths on a two-dimensional objective."""
import argparse
import numpy as np
from optimization_lab import minimize
from optimization_lab.functions import FUNCTIONS


def compare(name="rosenbrock", methods=("gd","momentum","adam","adamw"), steps=300, lr=.002):
    f=FUNCTIONS[name]
    return {m:minimize(f.fun,f.grad,[-1.2,1.],method=m,lr=lr,steps=steps,record_path=True)
            for m in methods}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--function",choices=FUNCTIONS,default="rosenbrock")
    args=p.parse_args()
    for name,r in compare(args.function).items():
        print(name,r.status,r.losses[-1])
