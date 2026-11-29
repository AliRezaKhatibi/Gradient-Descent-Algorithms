import pytest
torch=pytest.importorskip("torch")
from optimization_lab.torch_backend import make_optimizer


@pytest.mark.parametrize("name", ["gd","sgd","momentum","nesterov","adam","adamw",
                                  "adagrad","adadelta","rmsprop","adamax","radam","nadam"])
def test_torch_optimizer(name):
    x=torch.nn.Parameter(torch.tensor([1.,-2.]))
    opt=make_optimizer([x],name,lr=.02)
    for _ in range(10):
        opt.zero_grad(); (x*x).sum().backward(); opt.step()
    assert float((x*x).sum().detach())<5.


def test_invalid():
    with pytest.raises(ValueError): make_optimizer([],"bad")


def test_cnn():
    from applications.tasks import cnn
    torch.set_num_threads(2)
    loss=cnn()
    assert loss[-1]<loss[0]


def test_cnn_comparison():
    from applications.cnn_compare import compare_cnn
    torch.set_num_threads(2)
    r=compare_cnn(epochs=1,methods=("sgd","adam"))
    assert set(r["results"])=={"sgd","adam"}
    assert all(0<=v[-1]["accuracy"]<=1 for v in r["results"].values())


def test_transformer():
    from applications.scientific import transformer_toy
    torch.set_num_threads(2)
    loss=transformer_toy()
    assert loss[-1]<loss[0]


@pytest.mark.parametrize("device",["cpu"]+["cuda"]*torch.cuda.is_available())
def test_tensor(device):
    from optimization_lab.device import minimize_tensor
    x,loss=minimize_tensor(lambda x:(x*x).sum(),[1.,2.],steps=30,device=device)
    assert x.device.type==device and loss[-1]<loss[0]
