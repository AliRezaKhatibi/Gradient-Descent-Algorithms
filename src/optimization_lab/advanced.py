"""Advanced vector updates and matrix-aware experimental optimizers.

Named methods expose explicit fixed hyperparameters, not framework defaults.
Matrix optimizers retain matrix shape (flattening would change the algorithm).
"""
import numpy as np

VECTOR_METHODS = {"adabelief","rprop","yogi","lamb","lars","radamw","adamod","normalized_gd"}


def vector_step(o, g, lr):
    """Use the base optimizer's owned state; NumPy only."""
    b1,b2,eps,wd=o.b1,o.b2,o.eps,o.wd
    method=o.method
    if method in {"radamw","lamb"}:
        # LAMB includes weight decay in the trust-ratio direction.
        if method=="radamw": o.x *= 1-lr*wd
    elif wd:
        g=g+wd*o.x
    if method=="rprop":
        if o.t==1: o.v.fill(o.lr)
        product=o.m*g
        o.v[:]=np.clip(o.v*np.where(product>0,1.2,np.where(product<0,.5,1)),1e-6,50)
        effective=np.where(product<0,0,g)
        o.x-=np.sign(effective)*o.v
        o.m[:]=effective
        return
    if method=="lars":
        normx=np.linalg.norm(o.x); normg=np.linalg.norm(g)
        ratio=.001*normx/normg if normx>0 and normg>0 else 1.
        o.m[:]=b1*o.m+ratio*g
        o.x-=lr*o.m
        return
    if method=="normalized_gd":
        o.x-=lr*g/max(np.linalg.norm(g),eps)
        return
    o.m[:]=b1*o.m+(1-b1)*g
    square=(g-o.m)**2 if method=="adabelief" else g*g
    if method=="yogi":
        o.v[:]=o.v+(1-b2)*np.sign(square-o.v)*square
    else:
        o.v[:]=b2*o.v+(1-b2)*square
    mh=o.m/(1-b1**o.t)
    vh=o.v/(1-b2**o.t)
    d=mh/(np.sqrt(vh)+eps)
    if method=="radamw":
        inf=2/(1-b2)-1
        rho=inf-2*o.t*b2**o.t/(1-b2**o.t)
        d=d*np.sqrt((rho-4)*(rho-2)*inf/((inf-4)*(inf-2)*rho)) if rho>4 and inf>4 else mh
    elif method=="lamb":
        d=d+wd*o.x
        a,b=np.linalg.norm(o.x),np.linalg.norm(d)
        d=d*(a/b if a>0 and b>0 else 1.)
    elif method=="adamod":
        rates=lr/(np.sqrt(vh)+eps)
        o.u[:]=.99*o.u+.01*rates
        o.x-=np.minimum(rates,o.u)*mh
        return
    o.x-=lr*d


class MatrixOptimizer:
    """Adafactor, clipped diagonal Sophia, Muon, full-matrix Shampoo.

    Sophia requires a caller-provided nonnegative diagonal curvature estimate
    each step. Muon uses Newton–Schulz orthogonalization on matrix momentum.
    Shampoo is an educational dense implementation: O(m²+n²) memory.
    """
    def __init__(self,x,method="adafactor",lr=.05,beta=.9,eps=1e-8,rho=.04):
        self.x=np.array(x,dtype=float,copy=True)
        if method not in {"adafactor","sophia","muon","shampoo"} or self.x.ndim!=2 or not self.x.size or not np.isfinite(self.x).all():
            raise ValueError("finite matrix and supported method required")
        if not (lr>0 and 0<=beta<1 and eps>0 and rho>0): raise ValueError("invalid parameters")
        self.method,self.lr,self.beta,self.eps,self.rho=method,lr,beta,eps,rho
        m,n=self.x.shape
        self.m=np.zeros_like(self.x) if method in {"sophia","muon"} else None
        self.row=np.zeros(m) if method=="adafactor" else None
        self.col=np.zeros(n) if method=="adafactor" else None
        self.left=np.eye(m)*eps if method=="shampoo" else None
        self.right=np.eye(n)*eps if method=="shampoo" else None
        self.t=0

    def step(self,g,curvature=None):
        g=np.asarray(g,dtype=float)
        if g.shape!=self.x.shape or not np.isfinite(g).all(): raise ValueError("invalid gradient")
        b,e=self.beta,self.eps
        if self.method=="adafactor":
            self.row[:]=b*self.row+(1-b)*np.mean(g*g+e,axis=1)
            self.col[:]=b*self.col+(1-b)*np.mean(g*g+e,axis=0)
            estimate=np.outer(self.row,self.col)/max(self.row.mean(),e)
            d=g/np.sqrt(estimate+e)
            d/=max(1.,np.sqrt(np.mean(d*d)))
        elif self.method=="sophia":
            h=np.asarray(curvature,dtype=float)
            if h.shape!=g.shape or not np.isfinite(h).all() or np.any(h<0): raise ValueError("nonnegative diagonal curvature required")
            self.m[:]=b*self.m+(1-b)*g
            d=np.clip(self.m/(self.rho*h+e),-1,1)
        elif self.method=="muon":
            self.m[:]=b*self.m+(1-b)*g
            d=b*self.m+(1-b)*g
            d=d/(np.linalg.norm(d)+e)
            transposed=d.shape[0]>d.shape[1]
            if transposed: d=d.T
            for _ in range(5):
                a=d@d.T
                d=3.4445*d+(-4.775*a+2.0315*(a@a))@d
            if transposed: d=d.T
            d*=max(1.,self.x.shape[0]/self.x.shape[1])**.5
        else:
            self.left+=g@g.T; self.right+=g.T@g
            def root(a):
                s,q=np.linalg.eigh(a)
                return (q*np.maximum(s,e)**(-.25))@q.T
            d=root(self.left)@g@root(self.right)
        self.x-=self.lr*d
        self.t+=1
        return self.x
