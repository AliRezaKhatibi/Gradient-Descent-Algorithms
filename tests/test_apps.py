import json
import sys
import numpy as np
import pytest
from applications.tasks import TASKS
from examples.compare import compare
from optimization_lab.cli import main
from optimization_lab import Optimizer, minimize, minimize_batches, schedule
from optimization_lab.second_order import newton, quasi_newton


@pytest.mark.parametrize("task", [n for n in TASKS if n!="cnn"])
def test_application(task):
    losses=TASKS[task]()
    assert np.isfinite(losses).all()
    assert losses[-1]<losses[0]


def test_cli(monkeypatch,capsys):
    monkeypatch.setattr(sys,"argv",["optimization-lab","--function","sphere","--method","gd","--steps","20"])
    main()
    data=json.loads(capsys.readouterr().out)
    assert data["loss"]<2.44 and data["steps"]==20


def test_compare():
    for r in compare(steps=20).values():
        assert np.isfinite(r.losses).all()
        assert r.path.shape==(21,2)


def test_validation():
    with pytest.raises(ValueError): schedule("invalid",.1)
    with pytest.raises(ValueError): schedule("cosine",.1,total=0)
    with pytest.raises(ValueError): schedule("constant",.1)(-1)
    with pytest.raises(ValueError): Optimizer([])
    with pytest.raises(ValueError): Optimizer([1]).step([1],lr=-1)
    f=lambda x: x@x
    g=lambda x: 2*x
    with pytest.raises(ValueError): minimize(f,g,[1],steps=-1)
    with pytest.raises(ValueError): minimize(f,g,[1],projection=lambda x:x,proximal=lambda x,lr:x)
    with pytest.raises(ValueError): minimize(lambda x:np.nan,g,[1])
    with pytest.raises(ValueError): minimize(f,lambda x:[1,2],[1])
    with pytest.raises(ValueError): minimize(f,g,[1],projection=lambda x:[1,2])
    with pytest.raises(ValueError): quasi_newton(f,g,[1],method="wrong")
    assert minimize(lambda x: f(x) if x[0]>0 else np.inf,g,[1],method="gd",lr=1).status=="nonfinite"
    assert minimize_batches(lambda x,i: g(x),lambda x:np.inf,[1],1,batch_size=1,epochs=1).status=="nonfinite"
    opt=Optimizer([1.,2.],method="gd")
    opt.step(opt.x)
    np.testing.assert_allclose(opt.x,[.99,1.98])


def test_newton_fallback():
    f=lambda x: x@x
    g=lambda x: 2*x
    for h in (lambda x:np.zeros((2,2)),lambda x:-2*np.eye(2)):
        x,loss=newton(f,g,h,[1,2])
        assert loss[-1]<loss[0]
