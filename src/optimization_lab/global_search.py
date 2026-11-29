"""Seeded black-box optimization, separate from gradient-based methods."""
from dataclasses import dataclass
import numpy as np


@dataclass
class SearchResult:
    x: np.ndarray
    loss: float
    history: np.ndarray
    evaluations: int


def global_minimize(fun,bounds,method="pso",seed=42,population=24,iterations=100):
    bounds=np.asarray(bounds,dtype=float)
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
        raise ValueError("finite ordered bounds required")
    if population<4 or iterations<1: raise ValueError("invalid budget")
    if method=="de":
        from scipy.optimize import differential_evolution
        history=[]
        def callback(intermediate_result):
            history.append(float(intermediate_result.fun))
        r=differential_evolution(fun,bounds,seed=seed,popsize=max(1,population//len(bounds)),
                                 maxiter=iterations,polish=False,callback=callback)
        return SearchResult(r.x,float(r.fun),np.array(history),r.nfev)
    if method=="cmaes":
        # CMA-ES via maintained cma library; no imitation of covariance adaptation.
        import cma
        lo,hi=bounds.T
        # optimize normalized coordinates to avoid unequal search scales
        es=cma.CMAEvolutionStrategy(np.full(len(lo),.5),.2,
                                   {"bounds":[0,1],"seed":seed or 1,"popsize":population,"verbose":-9})
        history=[]; count=0
        for _ in range(iterations):
            xs=es.ask(); vals=[float(fun(lo+np.array(z)*(hi-lo))) for z in xs]
            es.tell(xs,vals); count+=len(xs); history.append(es.result.fbest)
        return SearchResult(lo+np.asarray(es.result.xbest)*(hi-lo),float(es.result.fbest),np.array(history),count)
    if method!="pso": raise ValueError("unknown global method")
    rng=np.random.default_rng(seed); lo,hi=bounds.T
    x=rng.uniform(lo,hi,(population,len(lo))); v=np.zeros_like(x)
    personal=x.copy(); scores=np.array([fun(z) for z in x],dtype=float)
    history=[float(scores.min())]
    for _ in range(iterations):
        best=personal[scores.argmin()]
        v=.7*v+1.4*rng.random(x.shape)*(personal-x)+1.4*rng.random(x.shape)*(best-x)
        raw=x+v; x=np.clip(raw,lo,hi); v[raw!=x]=0
        current=np.array([fun(z) for z in x],dtype=float)
        improved=current<scores; personal[improved]=x[improved]; scores[improved]=current[improved]
        history.append(float(scores.min()))
    i=scores.argmin()
    return SearchResult(personal[i].copy(),float(scores[i]),np.array(history),population*(iterations+1))


def pareto_mask(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or not np.isfinite(values).all(): raise ValueError("finite objective matrix required")
    return np.array([not np.any(np.all(values<=v,axis=1)&np.any(values<v,axis=1)) for v in values])


def multiobjective(functions,bounds,weights,seed=42,iterations=20):
    """Weighted-sum scalarization; cannot cover unsupported nonconvex fronts."""
    weights=np.asarray(weights,dtype=float)
    if weights.ndim!=2 or weights.shape[1]!=len(functions) or np.any(weights<0) or np.any(weights.sum(1)<=0):
        raise ValueError("invalid weights")
    xs=[]
    for w in weights:
        w=w/w.sum()
        r=global_minimize(lambda x:sum(a*f(x) for a,f in zip(w,functions)),bounds,seed=seed,iterations=iterations)
        xs.append(r.x)
    values=np.array([[f(x) for f in functions] for x in xs])
    mask=pareto_mask(values)
    return np.array(xs)[mask],values[mask]
