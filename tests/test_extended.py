import json
import numpy as np
import pytest
from optimization_lab import Optimizer,minimize,native_available
from optimization_lab.core import METHODS
from optimization_lab.advanced import MatrixOptimizer,VECTOR_METHODS
from optimization_lab.suite import SUITE,FAMILIES
from optimization_lab.checkpoint import save_checkpoint,load_checkpoint
from optimization_lab.numerical import solve,line_search,sparse_least_squares,SCIPY_METHODS
from optimization_lab.global_search import global_minimize,multiobjective,pareto_mask
from optimization_lab.expressions import objective,finite_gradient,finite_hessian
from optimization_lab.advisor import advise,benchmark_backend,hardware
from optimization_lab.research import repeated,summarize,tune,sensitivity,export_report,resource_snapshot,paired_comparison
from applications.scientific import TASKS


@pytest.mark.parametrize("name",SUITE)
@pytest.mark.parametrize("point",[[.73,-.42],[.12,.31],[-.56,.91]])
def test_suite_gradients(name,point):
    f=SUITE[name]; x=np.array(point)
    np.testing.assert_allclose(f.grad(x),finite_gradient(f.fun,x,1e-6),rtol=3e-5,atol=4e-5)


@pytest.mark.parametrize("method",METHODS)
@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_resume(method,dtype,tmp_path):
    a=Optimizer(np.array([1.,2.,3.],dtype=dtype),method,backend="numpy")
    for _ in range(5): a.step(2*a.gradient_point())
    p=tmp_path/"state.npz"; save_checkpoint(a,p); b=load_checkpoint(p,backend="numpy")
    for _ in range(10):
        a.step(2*a.gradient_point()); b.step(2*b.gradient_point())
    assert a.t==b.t
    for k in ("x","m","v","u"): np.testing.assert_array_equal(getattr(a,k),getattr(b,k))


@pytest.mark.parametrize("method",["adafactor","sophia","muon","shampoo"])
@pytest.mark.parametrize("shape",[(3,2),(2,3),(4,4)])
def test_matrix(method,shape):
    x=np.random.default_rng(10).normal(size=shape)
    o=MatrixOptimizer(x,method,lr=.02)
    for _ in range(40): o.step(2*o.x,curvature=np.ones(shape)*2)
    assert np.linalg.norm(o.x)<np.linalg.norm(x)
    assert o.t==40


@pytest.mark.parametrize("method",["adafactor","sophia","muon","shampoo"])
def test_matrix_resume(method,tmp_path):
    a=MatrixOptimizer(np.ones((2,3)),method)
    a.step(2*a.x,curvature=np.ones((2,3)))
    p=tmp_path/"matrix.npz"; save_checkpoint(a,p); b=load_checkpoint(p)
    for opt in (a,b): opt.step(2*opt.x,curvature=np.ones((2,3)))
    np.testing.assert_allclose(a.x,b.x,rtol=0,atol=0)
    assert a.t==b.t


@pytest.mark.parametrize("method",SCIPY_METHODS)
def test_solvers(method):
    f=lambda x:x@x; g=lambda x:2*x; h=lambda x:2*np.eye(len(x))
    r=solve(f,[1.,2.],method,grad=g,hess=h,maxiter=400)
    assert r.fun<1e-5


@pytest.mark.parametrize("kind",["armijo","wolfe","strong_wolfe"])
def test_line_search(kind):
    f=lambda x:x@x; g=lambda x:2*x
    x=np.array([1.,2.]); d=-g(x)
    a=line_search(f,g,x,d,kind=kind)
    assert a is not None and f(x+a*d)<f(x)


@pytest.mark.parametrize("method",["pso","de","cmaes"])
@pytest.mark.parametrize("seed",[42,43])
def test_global(method,seed):
    f=lambda x:sum((x-.3)**2)
    a=global_minimize(f,[(-2,2)]*2,method=method,seed=seed,iterations=30)
    b=global_minimize(f,[(-2,2)]*2,method=method,seed=seed,iterations=30)
    assert a.loss<.01 and a.evaluations>0 and np.allclose(a.x,b.x)


def test_multiobjective():
    x,v=multiobjective([lambda x:sum((x-1)**2),lambda x:sum((x+1)**2)],[(-2,2)]*2,
                       [[1,0],[.5,.5],[0,1]],iterations=30)
    assert len(x)>=2 and pareto_mask(v).all()
    np.testing.assert_array_equal(pareto_mask([[1,1],[2,2],[0,3]]),[1,0,1])


@pytest.mark.parametrize("task",[k for k in TASKS if k!="transformer_toy"])
def test_scientific(task):
    loss=TASKS[task]()
    assert np.isfinite(loss).all() and loss[-1]<loss[0]


@pytest.mark.parametrize("expr",["x*x+y*y","sin(x)+cos(y)","exp(-x)+log(y)","sqrt(x)+abs(y)","tanh(x)+pi/e","-(x-y)**2"])
def test_expression(expr):
    f=objective(expr); x=np.array([.7,.8])
    assert np.isfinite(f(x))
    assert np.isfinite(finite_gradient(f,x)).all()
    h=finite_hessian(f,x)
    np.testing.assert_allclose(h,h.T)


@pytest.mark.parametrize("expr",["z","[x,y]","x[0]","x.real","f(x)","sin(x,y)","sin(x=2)","True","1e100","x//y","lambda x:x"])
def test_restricted_expression(expr):
    with pytest.raises(ValueError): objective(expr)


@pytest.mark.skipif(not native_available(),reason="native not installed")
@pytest.mark.parametrize("dtype",[np.float32,np.float64])
@pytest.mark.parametrize("size",[1,7,8,15,16,17,100003])
def test_simd(dtype,size):
    import optimization_native as native
    x=np.linspace(-2,2,size,dtype=dtype); g=x.copy()
    a=Optimizer(x,"gd",backend="numpy",compact=True,weight_decay=.1)
    a.step(g)
    for isa in native.simd_features()+["auto"]:
        b=Optimizer(x,"gd",backend="rust",compact=True,weight_decay=.1,isa=isa)
        b.step(g)
        np.testing.assert_allclose(a.x,b.x,atol=1e-6,rtol=1e-6)
        assert b.m.nbytes+b.v.nbytes+b.u.nbytes==0


def test_advisor():
    g=lambda x:2*x
    assert advise(g,[1.,2.],lambda x:2*np.eye(2))["method"]=="gd"
    assert advise(g,[1.,2.],lambda x:np.diag([1.,100.]))["method"]=="bfgs"
    assert advise(g,[1.,2.],sparse=True)["method"]=="sparse_lsmr"
    assert advise(g,[1.,2.],stochastic=True)["method"]=="adam"
    assert len(advise(g,[1.,2.],lambda x:np.diag([1.,-1.]))["rationale"])==2
    assert benchmark_backend("adam",128)["backend"] in {"numpy","rust"}
    assert benchmark_backend("yogi",128)["backend"]=="numpy"
    assert hardware()["logical_cores"]>0


def test_research(tmp_path):
    f=lambda x:x@x; g=lambda x:2*x
    rows=repeated(f,g,2,steps=20)
    assert len(rows)==12
    s=summarize(rows); assert len(s)==4 and all(r["valid"]==3 for r in s)
    assert tune(f,g,2,steps=20)["best"] is not None
    assert len(sensitivity(f,g,[1.,2.],"adam",[.01,.1],steps=20))==2
    paired=paired_comparison(rows,("gd",.01),("adam",.01))
    assert paired["n"]==3 and 0<=paired["wilcoxon_p"]<=1
    assert paired_comparison(rows,("gd",.01),("gd",.01))["wilcoxon_p"]==1
    with pytest.raises(ValueError): paired_comparison(rows,("gd",.01),("missing",.01))
    for p in export_report(rows,tmp_path): assert p.stat().st_size>30
    assert json.loads((tmp_path/"report.json").read_text())["summary"]==s
    assert resource_snapshot()["rss_bytes"]>0


def test_errors(tmp_path):
    with pytest.raises(ValueError): MatrixOptimizer([1])
    with pytest.raises(ValueError): MatrixOptimizer([[1]],lr=-1)
    with pytest.raises(ValueError): MatrixOptimizer([[1]]).step([1])
    with pytest.raises(ValueError): MatrixOptimizer([[1]],"sophia").step([[1]])
    with pytest.raises(ValueError): Optimizer([1],compact=True)
    with pytest.raises(ValueError): solve(lambda x:x@x,[1],method="bad")
    with pytest.raises(ValueError): solve(lambda x:x@x,[1],method="trust_region")
    with pytest.raises(ValueError): solve(lambda x:x@x,[1],method="cg",bounds=[(-1,1)])
    with pytest.raises(ValueError): sparse_least_squares(np.eye(2),[1,2])
    with pytest.raises(ValueError): line_search(lambda x:x@x,lambda x:2*x,[1],[1])
    with pytest.raises(ValueError): line_search(None,None,[1],[1],kind="bad")
    with pytest.raises(ValueError): global_minimize(None,[(2,1)])
    with pytest.raises(ValueError): global_minimize(None,[(0,1)],population=2)
    with pytest.raises(ValueError): global_minimize(None,[(0,1)],method="bad")
    with pytest.raises(ValueError): pareto_mask([1,2])
    with pytest.raises(ValueError): multiobjective([None],[(0,1)],[[0]])
    with pytest.raises(ValueError): objective("x"*301)
    with pytest.raises(ValueError): advise(lambda x:[1],[1,2])
    with pytest.raises(ValueError): advise(lambda x:2*x,[1,2],lambda x:np.eye(3))
    with pytest.raises(ValueError): benchmark_backend("adam",0)
    np.savez(tmp_path/"bad.npz",meta=np.array('{"version": 2}'))
    with pytest.raises(ValueError): load_checkpoint(tmp_path/"bad.npz")


def test_checkpoint_corruption(tmp_path):
    o=Optimizer([1.,2.]); p=tmp_path/"state.npz"; save_checkpoint(o,p)
    with np.load(p,allow_pickle=False) as d: arrays={k:d[k] for k in d.files}
    arrays["m"]=np.ones(3); np.savez(p,**arrays)
    with pytest.raises(ValueError): load_checkpoint(p)
    assert Optimizer([1.,2.],backend="benchmark").backend in {"numpy","rust"}


def test_optional_deps(monkeypatch):
    import builtins,importlib.util
    original=builtins.__import__
    spec=importlib.util.find_spec
    def fake_import(name,*args,**kwargs):
        if name in {"torch","psutil"}: raise ImportError(name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,"__import__",fake_import)
    monkeypatch.setattr(importlib.util,"find_spec",lambda name,*a,**k:None if name=="torch" else spec(name,*a,**k))
    assert hardware()["ram_bytes"] is None and not hardware()["cuda"]
    assert resource_snapshot()["cpu_percent"] is None


def test_native_unavailable(monkeypatch):
    import optimization_lab.core as core
    monkeypatch.setattr(core,"_native",None)
    with pytest.raises(RuntimeError): Optimizer([1.],backend="rust")
    if native_available(): pytest.fail("mock should disable native")
    assert Optimizer([1.]).backend=="numpy"


def test_failed_search():
    assert line_search(lambda x:x@x,lambda x:2*x,[1.],[-2.],maxiter=0) is None
