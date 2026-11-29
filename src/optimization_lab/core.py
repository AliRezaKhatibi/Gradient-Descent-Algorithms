"""Reference and fused native first-order optimizers."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import math
import numpy as np
from .advanced import VECTOR_METHODS, vector_step

try:
    import optimization_native as _native
except ImportError:
    _native = None

METHODS = {"gd": 0, "sgd": 0, "mini_batch": 0, "momentum": 1, "nesterov": 2,
           "adagrad": 3, "rmsprop": 4, "adadelta": 5, "adam": 7, "adamw": 8,
           "adamax": 9, "nadam": 10, "radam": 11, "lion": 12,
           "signsgd": 13, "amsgrad": 14}
METHODS.update({name: 100 for name in sorted(VECTOR_METHODS)})


def native_available():
    return _native is not None


class Optimizer:
    """Stateful vector optimizer; pass gradients evaluated at gradient_point().

    The native backend updates owned contiguous buffers in place. Auto uses
    native for adaptive methods when installed and large vectors for GD.
    """
    def __init__(self, x, method="adam", *, lr=0.01, beta1=0.9, beta2=0.999,
                 eps=1e-8, weight_decay=0., backend="auto", dtype=None, compact=False, isa="auto"):
        if method not in METHODS or backend not in {"auto", "numpy", "rust", "benchmark"}:
            raise ValueError("unknown optimizer or backend")
        if not (math.isfinite(lr) and lr > 0 and 0 <= beta1 < 1 and 0 <= beta2 < 1
                and math.isfinite(eps) and eps > 0
                and math.isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError("invalid hyperparameters")
        a = np.asarray(x, dtype=dtype)
        if a.dtype not in (np.float32, np.float64):
            a = a.astype(np.float64)
        self.x = np.array(a, order="C", copy=True)
        if self.x.ndim != 1 or not self.x.size or not np.isfinite(self.x).all():
            raise ValueError("x must be a nonempty finite vector")
        if backend == "rust" and not native_available():
            raise RuntimeError("Rust extension unavailable; install ./native")
        if method in VECTOR_METHODS and backend == "rust":
            raise ValueError("advanced vector methods currently use NumPy")
        if compact and method not in {"gd","sgd","mini_batch"}:
            raise ValueError("compact mode is for stateless gradient descent")
        if backend=="benchmark":
            from .advisor import benchmark_backend
            backend=benchmark_backend(method,a.size,a.dtype.name)["backend"]
        prefer_native = method not in {"gd", "sgd", "mini_batch"} or a.size >= 65536
        self.backend = ("rust" if native_available() and prefer_native else "numpy") if backend == "auto" else backend
        if method in VECTOR_METHODS: self.backend="numpy"
        self.compact,self.isa=bool(compact),isa
        self.method, self.lr = method, lr
        self.b1, self.b2, self.eps, self.wd = beta1, beta2, eps, weight_decay
        self.m, self.v, self.u = (np.zeros(0,dtype=self.x.dtype) if compact else np.zeros_like(self.x) for _ in range(3))
        self.t = 0

    def gradient_point(self, lr=None):
        lr = self.lr if lr is None else lr
        return self.x - lr*self.b1*self.m if self.method == "nesterov" else self.x

    def step(self, gradient, lr=None):
        lr = self.lr if lr is None else float(lr)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and nonnegative")
        g = np.asarray(gradient, dtype=self.x.dtype)
        if g.shape != self.x.shape or not np.isfinite(g).all():
            raise ValueError("gradient shape or finite check failed")
        # Avoid aliasing native mutable buffers with a caller-provided view.
        if any(np.shares_memory(g, a) for a in (self.x, self.m, self.v, self.u)):
            g = g.copy()
        g = np.ascontiguousarray(g)
        self.t += 1
        b1, b2, eps, wd = self.b1, self.b2, self.eps, self.wd
        c1, c2 = 1-b1**self.t, 1-b2**self.t
        rho_inf = 2/(1-b2)-1
        rho = rho_inf - 2*self.t*b2**self.t/c2
        rect = math.sqrt((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho)) if rho > 4 and rho_inf > 4 else 0.
        k = METHODS[self.method]
        if self.method in VECTOR_METHODS:
            vector_step(self,g,lr)
            return self.x
        if k==0 and self.backend=="rust" and hasattr(_native,"gd_f32"):
            fn=_native.gd_f32 if self.x.dtype==np.float32 else _native.gd_f64
            fn(self.x,g,lr,wd,self.isa)
            return self.x
        if k==0 and self.compact:
            self.x-=lr*(g+wd*self.x) if wd else lr*g
            return self.x
        if self.backend == "rust":
            fn = _native.step_f32 if self.x.dtype == np.float32 else _native.step_f64
            fn(self.x, g, self.m, self.v, self.u, k, lr, b1, b2, eps, wd, c1, c2, rect)
            return self.x
        if k in (8, 12):
            self.x *= 1-lr*wd
        elif wd:
            g = g + wd*self.x
        if k == 0:
            d = g
        elif k in (1, 2):
            self.m *= b1
            self.m += g
            d = self.m
        elif k == 3:
            self.v += g*g
            d = g/(np.sqrt(self.v)+eps)
        elif k in (4, 5):
            self.v *= b2
            self.v += (1-b2)*g*g
            if k == 5:
                d = np.sqrt(self.u+eps)/np.sqrt(self.v+eps)*g
                self.u *= b2
                self.u += (1-b2)*d*d
            else:
                d = g/(np.sqrt(self.v)+eps)
        elif k == 13:
            d = np.sign(g)
        elif k == 12:
            d = np.sign(b1*self.m+(1-b1)*g)
            self.m *= b2
            self.m += (1-b2)*g
        else:
            self.m *= b1
            self.m += (1-b1)*g
            if k == 9:
                np.maximum(b2*self.v, np.abs(g), out=self.v)
                d = (self.m/c1)/(self.v+eps)
            else:
                self.v *= b2
                self.v += (1-b2)*g*g
                mh = self.m/c1
                if k == 14:
                    np.maximum(self.u,self.v,out=self.u)
                den = np.sqrt((self.u if k == 14 else self.v)/c2)+eps
                if k == 10:
                    d = (b1*mh+(1-b1)*g/c1)/den
                elif k == 11:
                    d = rect*mh/den if rect else mh
                else:
                    d = mh/den
        self.x -= lr*d
        return self.x


@dataclass
class Result:
    x: np.ndarray
    losses: np.ndarray
    gradient_norms: np.ndarray
    path: np.ndarray | None
    steps: int
    gradient_evaluations: int
    status: str
    backend: str


def minimize(fun: Callable, grad: Callable, x0, *, method="adam", steps=500,
             tol=1e-8, record_path=False, lr_schedule=None, projection=None,
             proximal=None, **kwargs):
    """Minimize a differentiable objective. Optional projection or prox(x, lr).

    Gradient norms refer to the gradient at the gradient evaluation point;
    loss and trajectory include the initial point. Constrained runs use a
    fixed update budget (raw gradient norm is not a stationarity certificate).
    """
    if not isinstance(steps, int) or steps < 0 or tol < 0:
        raise ValueError("invalid steps or tolerance")
    if projection is not None and proximal is not None:
        raise ValueError("choose a projection or proximal operator, not both")
    opt = Optimizer(x0, method, **kwargs)
    losses = [float(fun(opt.x))]
    norms, path = [], [opt.x.copy()] if record_path else None
    status = "budget"
    if not np.isfinite(losses[0]):
        raise ValueError("initial objective is not finite")
    for i in range(steps):
        lr = opt.lr if lr_schedule is None else lr_schedule(i)
        g = np.asarray(grad(opt.gradient_point(lr)), dtype=opt.x.dtype)
        if g.shape != opt.x.shape:
            raise ValueError("gradient shape mismatch")
        norm = float(np.linalg.norm(g))
        norms.append(norm)
        if not np.isfinite(norm):
            status = "nonfinite"
            break
        if norm <= tol and projection is None and proximal is None and opt.wd == 0:
            status = "converged"
            break
        opt.step(g, lr)
        mapped = projection(opt.x) if projection else proximal(opt.x, lr) if proximal else opt.x
        if np.shape(mapped) != opt.x.shape:
            raise ValueError("projection/proximal shape mismatch")
        opt.x[:] = mapped
        losses.append(float(fun(opt.x)))
        if path is not None:
            path.append(opt.x.copy())
        if not np.isfinite(opt.x).all() or not np.isfinite(losses[-1]):
            status = "nonfinite"
            break
    return Result(opt.x.copy(), np.array(losses), np.array(norms),
                  None if path is None else np.array(path), opt.t, len(norms), status, opt.backend)


def minimize_batches(component_gradient, objective, x0, n_samples, *, batch_size=32,
                     epochs=20, seed=42, method="sgd", **kwargs):
    """Finite-sum SGD: gradient callback receives x and sampled indices."""
    if not (isinstance(n_samples, int) and isinstance(batch_size, int)
            and isinstance(epochs, int) and 1 <= batch_size <= n_samples and epochs >= 0):
        raise ValueError("invalid sample/batch/epoch sizes")
    opt = Optimizer(x0, method, **kwargs)
    rng = np.random.default_rng(seed)
    losses = [float(objective(opt.x))]
    norms = []
    count = 0
    for _ in range(epochs):
        indices = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch = indices[start:start+batch_size]
            g = component_gradient(opt.gradient_point(), batch)
            norms.append(float(np.linalg.norm(g)))
            opt.step(g)
            count += len(batch)
        losses.append(float(objective(opt.x)))
        if not np.isfinite(losses[-1]):
            return Result(opt.x.copy(), np.array(losses), np.array(norms), None, opt.t, count, "nonfinite", opt.backend)
    return Result(opt.x.copy(), np.array(losses), np.array(norms), None, opt.t, count, "budget", opt.backend)
