import numpy as np
import pytest
from optimization_lab import Optimizer, minimize, minimize_batches, native_available, schedule
from optimization_lab.core import METHODS
from optimization_lab.advanced import VECTOR_METHODS
from optimization_lab.functions import FUNCTIONS
from optimization_lab.second_order import newton, quasi_newton


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [np.float32,np.float64])
@pytest.mark.parametrize("wd", [0.,.01])
def test_decreases(method,dtype,wd):
    f=FUNCTIONS["sphere"]
    x=np.array([1.,-2.,3.],dtype=dtype)
    r=minimize(f.fun,f.grad,x,method=method,lr=.05,steps=50,weight_decay=wd,backend="numpy",record_path=True)
    assert r.losses[-1]<r.losses[0]
    assert r.x.dtype==dtype
    assert r.path.shape==(r.steps+1,3)
    assert np.array_equal(x,[1,-2,3])
    assert r.gradient_evaluations>=r.steps


@pytest.mark.skipif(not native_available(), reason="native wheel not installed")
@pytest.mark.parametrize("method", [m for m in METHODS if m not in VECTOR_METHODS])
@pytest.mark.parametrize("dtype", [np.float32,np.float64])
@pytest.mark.parametrize("wd", [0.,.01])
def test_native_parity(method,dtype,wd):
    x=np.linspace(-2,2,513,dtype=dtype)
    a=Optimizer(x,method,lr=.015,weight_decay=wd,backend="numpy")
    b=Optimizer(x,method,lr=.015,weight_decay=wd,backend="rust")
    for _ in range(30):
        a.step(a.gradient_point()*2)
        b.step(b.gradient_point()*2)
    for attr in ["x","m","v","u"]:
        np.testing.assert_allclose(getattr(a,attr),getattr(b,attr),rtol=2e-4,atol=2e-6)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_gradient(name):
    f=FUNCTIONS[name]
    x=np.array([.73,-.42])
    h=1e-6
    numerical=np.array([(f.fun(x+h*d)-f.fun(x-h*d))/(2*h) for d in np.eye(2)])
    np.testing.assert_allclose(f.grad(x),numerical,rtol=1e-5,atol=1e-5)


@pytest.mark.parametrize("kind", ["constant","step","exponential","cosine","warmup"])
def test_schedule(kind):
    s=schedule(kind,.1,total=10,warmup=4)
    values=[s(i) for i in range(20)]
    assert all(0<=i<=.1 for i in values)
    assert values==sorted(values,reverse=kind!="warmup")


def test_batches():
    y=np.arange(13.)
    def grad(x,i): return np.array([2*np.mean(x[0]-y[i])])
    def f(x): return np.mean((x[0]-y)**2)
    a=minimize_batches(grad,f,[0],len(y),batch_size=5,epochs=7,lr=.02)
    b=minimize_batches(grad,f,[0],len(y),batch_size=5,epochs=7,lr=.02)
    assert a.steps==21 and a.gradient_evaluations==91
    np.testing.assert_array_equal(a.losses,b.losses)
    assert a.losses[-1]<a.losses[0]
    a=minimize_batches(grad,f,[0],len(y),batch_size=len(y),epochs=5,lr=.02)
    b=minimize(f,lambda x:grad(x,np.arange(len(y))),[0],method="gd",steps=5,lr=.02)
    np.testing.assert_allclose(a.losses,b.losses)


def test_projection_and_prox():
    f=lambda x:np.sum((x-3)**2)
    g=lambda x:2*(x-3)
    r=minimize(f,g,[0.,0.],method="gd",lr=.1,projection=lambda x:np.clip(x,-1,1),steps=50)
    np.testing.assert_allclose(r.x,1.)
    r=minimize(f,g,[0.,0.],method="gd",lr=.1,proximal=lambda x,lr:np.sign(x)*np.maximum(abs(x)-lr,0),steps=100)
    np.testing.assert_allclose(r.x,2.5,atol=1e-8)


def test_second_order():
    f=FUNCTIONS["sphere"]
    x,l=newton(f.fun,f.grad,lambda x:2*np.eye(len(x)),[1,2])
    np.testing.assert_allclose(x,0)
    assert l[-1]==0
    for kind in ("bfgs","lbfgs"):
        r=quasi_newton(f.fun,f.grad,[1,2],method=kind)
        assert r.success and r.fun<1e-10


@pytest.mark.parametrize("kwargs", [{"lr":0},{"beta1":1},{"eps":0},{"weight_decay":-1},{"method":"unknown"},{"backend":"unknown"}])
def test_invalid(kwargs):
    with pytest.raises(ValueError): Optimizer([1.,2.],**kwargs)


def test_edge_cases():
    f=FUNCTIONS["sphere"]
    assert minimize(f.fun,f.grad,[0,0]).status=="converged"
    assert minimize(f.fun,f.grad,[1,2],steps=0).steps==0
    opt=Optimizer([1,2],backend="numpy")
    for bad in [[1],[np.nan,1]]:
        with pytest.raises(ValueError): opt.step(bad)
    assert minimize(f.fun,lambda x:np.full_like(x,np.nan),[1.,2.]).status=="nonfinite"
    with pytest.raises(ValueError): minimize_batches(None,None,[1],2,batch_size=3)


@pytest.mark.skipif(not native_available(),reason="native wheel not installed")
def test_native_parallel():
    x=np.linspace(-1,1,262144,dtype=np.float32)
    a=Optimizer(x,backend="numpy")
    b=Optimizer(x,backend="rust")
    a.step(x); b.step(x)
    np.testing.assert_allclose(a.x,b.x,atol=1e-6)

def test_auto_selection():
    assert Optimizer([1,2],method="gd").backend=="numpy"
    assert Optimizer([1,2],method="adam").backend==("rust" if native_available() else "numpy")
