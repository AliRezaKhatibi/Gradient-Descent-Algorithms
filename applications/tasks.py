"""Deterministic, small CPU applications. Run with python -m applications.tasks NAME."""
import argparse
import json
import numpy as np
from optimization_lab import minimize, minimize_batches
from optimization_lab.core import Optimizer


def linear():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(256,3))
    y=x@np.array([2.,-1.,.5])+.03*rng.normal(size=256)
    f=lambda w:np.mean((x@w-y)**2)
    r=minimize_batches(lambda w,i:2*x[i].T@(x[i]@w-y[i])/len(i),f,np.zeros(3),len(y),
                       batch_size=32,epochs=30,lr=.05)
    return r.losses


def logistic():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(256,3))
    y=(x@np.array([2.,-1.,.5])>0).astype(float)
    f=lambda w:np.mean(np.logaddexp(0,x@w)-y*(x@w))
    def g(w):
        p=1/(1+np.exp(-np.clip(x@w,-50,50)))
        return x.T@(p-y)/len(x)
    return minimize(f,g,np.zeros(3),method="adam",lr=.1,steps=250).losses


def neural():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(256,2))
    y=np.sin(x[:,0])+x[:,1]**2
    def unpack(w):
        return w[:16].reshape(2,8),w[16:24],w[24:32],w[32]
    def forward(w):
        a,b,c,d=unpack(w)
        h=np.tanh(x@a+b)
        return h,h@c+d-y
    def grad(w):
        _,_,c,_=unpack(w)
        h,e=forward(w)
        de=2*e/len(x)
        dh=de[:,None]*c*(1-h*h)
        return np.r_[(x.T@dh).ravel(),dh.sum(0),h.T@de,de.sum()]
    return minimize(lambda w:np.mean(forward(w)[1]**2),grad,rng.normal(0,.2,33),
                    lr=.02,steps=500).losses


def denoise():
    rng=np.random.default_rng(42)
    a=np.linspace(-1,1,32)
    clean=(a[:,None]**2+a[None,:]**2<.45).astype(float)
    noisy=clean+.2*rng.normal(size=clean.shape)
    def f(w):
        z=w.reshape(clean.shape)
        return np.sum((z-noisy)**2)+.12*sum(np.sum(np.diff(z,axis=i)**2) for i in (0,1))
    def g(w):
        z=w.reshape(clean.shape)
        d=2*(z-noisy)
        for i in (0,1):
            diff=np.diff(z,axis=i)
            if i==0: d[:-1]-=.24*diff; d[1:]+=.24*diff
            else: d[:,:-1]-=.24*diff; d[:,1:]+=.24*diff
        return d.ravel()
    return minimize(f,g,noisy.ravel(),method="gd",lr=.1,steps=100).losses


def reconstruction():
    rng=np.random.default_rng(42)
    x=np.zeros(64); x[10:18]=1; x[40:44]=.6
    a=rng.normal(size=(48,64))/np.sqrt(48)
    y=a@x
    f=lambda z:.5*np.sum((a@z-y)**2)
    r=minimize(f,lambda z:a.T@(a@z-y),np.zeros(64),method="gd",lr=.15,steps=300,
               proximal=lambda z,lr:np.sign(z)*np.maximum(abs(z)-lr*.015,0))
    return r.losses


def matrix_factorization():
    rng=np.random.default_rng(42)
    y=rng.normal(size=(20,3))@rng.normal(size=(3,12))
    mask=rng.random(y.shape)<.8
    def uv(w): return w[:60].reshape(20,3),w[60:].reshape(3,12)
    def f(w):
        u,v=uv(w)
        return np.mean(((u@v-y)*mask)**2)
    def g(w):
        u,v=uv(w); e=2*(u@v-y)*mask/y.size
        return np.r_[(e@v.T).ravel(),(u.T@e).ravel()]
    return minimize(f,g,rng.normal(0,.1,96),lr=.03,steps=400).losses


def rbf():
    x=np.linspace(-2,2,128); y=np.sin(3*x)
    centers=np.linspace(-2,2,16)
    a=np.exp(-((x[:,None]-centers)/.3)**2)
    return minimize(lambda w:np.mean((a@w-y)**2),lambda w:2*a.T@(a@w-y)/len(x),
                    np.zeros(16),lr=.05,steps=250).losses


def curve():
    x=np.linspace(0,2,100); y=2*np.exp(-1.4*x)
    def f(w): return np.mean((w[0]*np.exp(-w[1]*x)-y)**2)
    def g(w):
        e=np.exp(-w[1]*x); d=2*(w[0]*e-y)/len(x)
        return np.array([d@e,d@(-w[0]*x*e)])
    return minimize(f,g,[1.,.5],lr=.03,steps=300,projection=lambda w:np.clip(w,0,5)).losses


def signal():
    rng=np.random.default_rng(42)
    t=np.linspace(0,1,256)
    a=np.column_stack([np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t),np.sin(2*np.pi*9*t)])
    y=a@np.array([1.,.3,.6])+.1*rng.normal(size=len(t))
    return minimize(lambda w:np.mean((a@w-y)**2),lambda w:2*a.T@(a@w-y)/len(t),
                    np.zeros(3),method="gd",lr=.1,steps=100).losses


def cnn():
    """Train a CNN on sklearn's bundled handwritten digits, no network required."""
    import torch
    from torch import nn
    from sklearn.datasets import load_digits
    from optimization_lab.torch_backend import make_optimizer
    torch.manual_seed(42)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data=load_digits()
    rng=np.random.default_rng(42)
    indices=rng.permutation(len(data.target))
    train,test=indices[:1400],indices[1400:]
    x=torch.tensor(data.images[:,None]/16,dtype=torch.float32,device=device)
    y=torch.tensor(data.target,dtype=torch.long,device=device)
    model=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                        nn.Flatten(),nn.Linear(256,10)).to(device)
    opt=make_optimizer(model.parameters(),"adam")
    loss_fn=nn.CrossEntropyLoss()
    losses=[]
    for epoch in range(5):
        model.train()
        for batch in np.array_split(rng.permutation(train),22):
            opt.zero_grad(); loss=loss_fn(model(x[batch]),y[batch]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): losses.append(float(loss_fn(model(x[test]),y[test]).item()))
    return np.array(losses)


TASKS={f.__name__:f for f in (linear,logistic,neural,denoise,reconstruction,matrix_factorization,rbf,curve,signal,cnn)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=TASKS)
    name=p.parse_args().name
    loss=TASKS[name]()
    print(json.dumps({"application":name,"initial_loss":float(loss[0]),"final_loss":float(loss[-1])}))
