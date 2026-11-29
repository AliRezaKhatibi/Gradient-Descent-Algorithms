"""Additional practical, deterministic optimization problems.

All are illustrative synthetic problems; no clinical or industrial claim.
Run python -m applications.scientific NAME.
"""
import argparse
import json
import numpy as np
from optimization_lab import minimize
from optimization_lab.numerical import solve,sparse_least_squares
from optimization_lab.global_search import multiobjective


def least_squares(a,b,initial=None,lr=.01,steps=300,projection=None,proximal=None):
    f=lambda x:np.mean((a@x-b)**2)
    g=lambda x:2*a.T@(a@x-b)/len(b)
    return minimize(f,g,np.zeros(a.shape[1]) if initial is None else initial,
                    lr=lr,steps=steps,projection=projection,proximal=proximal).losses


def super_resolution():
    # Reconstruct a 24x24 image from 12x12 block averages and smoothness.
    n=24; t=np.linspace(-1,1,n); clean=np.exp(-5*(t[:,None]**2+t[None,:]**2))
    clean+=.4*((abs(t[:,None]-.3)<.18)&(abs(t[None,:]+.3)<.18))
    down=lambda z:z.reshape(n//2,2,n//2,2).mean(axis=(1,3))
    target=down(clean)
    def f(w):
        z=w.reshape(n,n)
        return .5*np.sum((down(z)-target)**2)+.015*sum(np.sum(np.diff(z,axis=i)**2) for i in (0,1))
    def g(w):
        z=w.reshape(n,n); d=np.repeat(np.repeat(down(z)-target,2,axis=0),2,axis=1)/4
        p=np.diff(z,axis=0); d[:-1]-=.03*p; d[1:]+=.03*p
        p=np.diff(z,axis=1); d[:,:-1]-=.03*p; d[:,1:]+=.03*p
        return d.ravel()
    return minimize(f,g,np.zeros(n*n),lr=.03,steps=300,projection=lambda x:np.clip(x,0,1)).losses


def maximum_likelihood():
    y=np.random.default_rng(42).normal(2,1.4,200)
    def f(w): return np.mean(w[1]+.5*(y-w[0])**2*np.exp(-2*w[1]))
    def g(w): return np.array([np.mean(w[0]-y)*np.exp(-2*w[1]),1-np.mean((y-w[0])**2)*np.exp(-2*w[1])])
    return minimize(f,g,[0.,0.],lr=.03,steps=300).losses


def feature_selection():
    rng=np.random.default_rng(42); a=rng.normal(size=(300,20))
    y=a[:,0]*2-a[:,5]+.05*rng.normal(size=300)
    return least_squares(a,y,lr=.05,proximal=lambda x,lr:np.sign(x)*np.maximum(abs(x)-lr*.05,0))


def energy_dispatch():
    cost=np.array([1.,2.,4.]); demand=6.
    f=lambda x:np.dot(cost,x*x)
    g=lambda x:2*cost*x
    initial=np.full(3,demand/3)
    r=solve(f,initial,"slsqp",grad=g,bounds=[(0,4)]*3,
            constraints=({"type":"eq","fun":lambda x:x.sum()-demand},))
    assert r.success and abs(r.x.sum()-demand)<1e-6
    return np.array([f(initial),r.fun])


def nonlinear_system():
    def f(x): return (x[0]**2+x[1]-3)**2+(x[0]+x[1]**2-3)**2
    def g(x):
        a,b=x; p,q=a*a+b-3,a+b*b-3
        return np.array([4*a*p+2*q,2*p+4*b*q])
    return minimize(f,g,[.4,.6],lr=.03,steps=300).losses


def engineering_calibration():
    t=np.linspace(0,4,100); y=1.5*(1-np.exp(-.8*t))
    def f(x): return np.mean((x[0]*(1-np.exp(-x[1]*t))-y)**2)
    def g(x):
        e=np.exp(-x[1]*t); diff=2*(x[0]*(1-e)-y)/len(t)
        return np.array([diff@(1-e),diff@(x[0]*t*e)])
    return minimize(f,g,[.5,.2],lr=.03,steps=400,projection=lambda x:np.clip(x,.01,5)).losses


def portfolio():
    # Synthetic variance minimization, not investment advice.
    cov=np.array([[.2,.04,.02],[.04,.1,.01],[.02,.01,.05]])
    f=lambda x:x@cov@x; g=lambda x:2*cov@x
    initial=np.full(3,1/3)
    r=solve(f,initial,"slsqp",grad=g,bounds=[(0,1)]*3,
            constraints=({"type":"eq","fun":lambda x:x.sum()-1},))
    assert r.success
    return np.array([f(initial),r.fun])


def sparse_tomography():
    from scipy.sparse import random
    a=random(100,40,density=.08,random_state=42,format="csr")
    truth=np.linspace(0,1,40); b=a@truth
    r=sparse_least_squares(a,b)
    return np.array([np.linalg.norm(b),r["residual"]])


def poisson_regression():
    rng=np.random.default_rng(42); a=rng.normal(size=(150,3))
    y=rng.poisson(np.exp(a@np.array([.2,.4,-.3])))
    def f(x):
        z=a@x
        return np.mean(np.exp(z)-y*z)
    def g(x): return a.T@(np.exp(a@x)-y)/len(y)
    return minimize(f,g,np.zeros(3),lr=.03,steps=200).losses


def ridge():
    rng=np.random.default_rng(42); a=rng.normal(size=(120,10)); y=a[:,0]+rng.normal(size=120)*.1
    return least_squares(np.vstack([a,.5*np.eye(10)]),np.r_[y,np.zeros(10)],lr=.05)


def robust_regression():
    rng=np.random.default_rng(42); a=rng.normal(size=(100,2)); y=a@np.array([1.,2.]); y[::10]+=20
    def f(x):
        r=a@x-y
        return np.mean(np.where(abs(r)<1,.5*r*r,abs(r)-.5))
    def g(x): return a.T@np.clip(a@x-y,-1,1)/len(y)
    return minimize(f,g,[0.,0.],lr=.03,steps=250).losses


def image_deblur():
    n=48; a=.5*np.eye(n)+.25*np.eye(n,k=1)+.25*np.eye(n,k=-1)
    truth=np.zeros(n); truth[12:32]=1; y=a@truth
    return least_squares(a,y,lr=.1,projection=lambda x:np.clip(x,0,1))


def inventory():
    # Allocate capacity to maximize concave utility; constraints remain explicit.
    f=lambda x:-np.dot([3.,2.,1.],np.log1p(x)); g=lambda x:-np.array([3.,2.,1.])/(1+x)
    initial=np.ones(3)
    r=solve(f,initial,"slsqp",grad=g,bounds=[(0,3)]*3,
            constraints=({"type":"ineq","fun":lambda x:3-x.sum()},))
    assert r.success
    return np.array([f(initial),r.fun])


def multiobjective_design():
    f=lambda x:np.sum((x-1)**2); g=lambda x:np.sum((x+1)**2)
    _,values=multiobjective([f,g],[(-2,2)]*2,[[1,0],[.5,.5],[0,1]],iterations=30)
    return np.array([8.,values.min()])


def transformer_toy():
    import torch
    from torch import nn
    from optimization_lab.torch_backend import make_optimizer
    torch.manual_seed(42)
    x=torch.randint(0,8,(40,4)); y=(x.sum(1)%2).long()
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(8,8)
            self.pos=nn.Parameter(torch.zeros(4,8))
            self.enc=nn.TransformerEncoderLayer(8,2,16,dropout=0.,batch_first=True)
            self.head=nn.Linear(8,2)
        def forward(self,x): return self.head(self.enc(self.emb(x)+self.pos).mean(1))
    model=Model(); opt=make_optimizer(model.parameters(),"adam",lr=.02); f=nn.CrossEntropyLoss()
    history=[]
    for _ in range(35):
        opt.zero_grad(); loss=f(model(x),y); loss.backward(); opt.step(); history.append(loss.item())
    return np.array(history)


TASKS={f.__name__:f for f in (super_resolution,maximum_likelihood,feature_selection,energy_dispatch,
 nonlinear_system,engineering_calibration,portfolio,sparse_tomography,poisson_regression,ridge,
 robust_regression,image_deblur,inventory,multiobjective_design,transformer_toy)}


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("name",choices=TASKS); a=p.parse_args()
    loss=TASKS[a.name]()
    print(json.dumps(dict(application=a.name,initial=float(loss[0]),final=float(loss[-1]))))
