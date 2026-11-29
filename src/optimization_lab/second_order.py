"""Second-order and quasi-Newton methods using explicit Hessians or SciPy."""
import numpy as np


def newton(fun, grad, hess, x0, *, maxiter=100, tol=1e-8):
    """Damped Newton with Armijo backtracking and steepest-descent fallback."""
    x = np.array(x0, dtype=float, copy=True)
    losses = [float(fun(x))]
    for _ in range(maxiter):
        g = np.asarray(grad(x))
        if np.linalg.norm(g) <= tol:
            break
        try:
            d = np.linalg.solve(hess(x), -g)
        except np.linalg.LinAlgError:
            d = -g
        if not np.isfinite(d).all() or g@d >= 0:
            d = -g
        alpha = 1.
        while alpha >= 1e-12:
            trial = x+alpha*d
            loss = float(fun(trial))
            if np.isfinite(loss) and loss <= losses[-1]+1e-4*alpha*(g@d):
                x = trial
                losses.append(loss)
                break
            alpha *= .5
        else:
            break
    return x, np.array(losses)


def quasi_newton(fun, grad, x0, *, method="bfgs", maxiter=100, bounds=None):
    from scipy.optimize import minimize
    if method not in {"bfgs", "lbfgs"} or (method == "bfgs" and bounds is not None):
        raise ValueError("use bfgs or lbfgs; bounds require lbfgs")
    return minimize(fun, x0, jac=grad, method="BFGS" if method == "bfgs" else "L-BFGS-B",
                    bounds=bounds, options={"maxiter": maxiter})
