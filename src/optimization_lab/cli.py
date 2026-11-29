"""Command line entry point."""
import argparse
import json
from .core import METHODS, minimize
from .functions import FUNCTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--function", choices=FUNCTIONS, default="sphere")
    p.add_argument("--method", choices=METHODS, default="adam")
    p.add_argument("--backend", choices=["auto","numpy","rust","benchmark"], default="auto")
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--start", type=float, nargs=2, default=[-1.2,1.])
    a = p.parse_args()
    f = FUNCTIONS[a.function]
    r = minimize(f.fun,f.grad,a.start,method=a.method,lr=a.lr,steps=a.steps,backend=a.backend)
    print(json.dumps({"x":r.x.tolist(),"loss":float(r.losses[-1]),"status":r.status,
                      "steps":r.steps,"backend":r.backend}))


if __name__ == "__main__":
    main()
