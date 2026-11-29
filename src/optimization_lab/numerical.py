"""Numerical solvers and explicit line-search conditions."""
import numpy as np

SCIPY_METHODS={"cg":"CG","trust_region":"trust-ncg","trust_exact":"trust-exact",
               "newton_cg":"Newton-CG","nelder_mead":"Nelder-Mead","powell":"Powell",
               "slsqp":"SLSQP","cobyla":"COBYLA","tnc":"TNC","bfgs":"BFGS","lbfgs":"L-BFGS-B"}


def solve(fun,x0,method="cg",grad=None,hess=None,bounds=None,constraints=(),maxiter=200):
    from scipy.optimize import minimize
    if method not in SCIPY_METHODS: raise ValueError("unknown numerical method")
    if method in {"trust_region","trust_exact","newton_cg"} and (grad is None or hess is None):
        raise ValueError("explicit gradient and Hessian required")
    if bounds is not None and method not in {"nelder_mead","powell","slsqp","cobyla","tnc","lbfgs"}:
        raise ValueError("method does not support bounds")
    if constraints and method not in {"slsqp","cobyla"}: raise ValueError("unsupported constraints")
    kw={"method":SCIPY_METHODS[method],"options":{"maxfun" if method=="tnc" else "maxiter":maxiter}}
    if method not in {"nelder_mead","powell","cobyla"}: kw["jac"]=grad
    if method in {"trust_region","trust_exact","newton_cg"}: kw["hess"]=hess
    if bounds is not None: kw["bounds"]=bounds
    if constraints: kw["constraints"]=constraints
    return minimize(fun,np.array(x0,dtype=float),**kw)


def line_search(fun,grad,x,d,kind="armijo",c1=1e-4,c2=.9,maxiter=40):
    """Return a verified step, or None; never silently accept a failed search."""
    if kind not in {"armijo","wolfe","strong_wolfe"} or not 0<c1<c2<1: raise ValueError("bad search")
    x=np.asarray(x,dtype=float); d=np.asarray(d,dtype=float)
    f=float(fun(x)); slope=float(np.dot(grad(x),d))
    if not np.isfinite(slope) or slope>=0: raise ValueError("not a descent direction")
    if kind!="armijo":
        from scipy.optimize import line_search as scipy_search
        alpha=scipy_search(fun,grad,x,d,c1=c1,c2=c2,maxiter=maxiter)[0]
        if alpha is None: return None
        value=float(fun(x+alpha*d)); s=float(np.dot(grad(x+alpha*d),d))
        if value>f+c1*alpha*slope or s<c2*slope: return None
        if kind=="strong_wolfe" and abs(s)>-c2*slope: return None
        return float(alpha)
    for i in range(maxiter):
        alpha=.5**i
        val=float(fun(x+alpha*d))
        if np.isfinite(val) and val<=f+c1*alpha*slope: return alpha
    return None


def sparse_least_squares(a,b,damp=0.,maxiter=None):
    """LSMR consumes sparse matrices without materializing a dense Hessian."""
    from scipy.sparse import issparse
    from scipy.sparse.linalg import lsmr
    if not issparse(a): raise ValueError("a must be a scipy sparse matrix")
    r=lsmr(a,np.asarray(b),damp=damp,maxiter=maxiter)
    return dict(x=r[0],status=r[1],iterations=r[2],residual=r[3])
