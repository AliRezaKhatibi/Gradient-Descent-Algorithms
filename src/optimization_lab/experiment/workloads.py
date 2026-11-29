"""Reference workloads, explicit dataset acquisition, and local extension registry."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .data import make_data, SplitData


@dataclass(frozen=True)
class Workload:
    data: SplitData
    model_factory: object


def _mlp(shape,outputs):
    import torch.nn as nn
    return nn.Sequential(nn.Flatten(),nn.Linear(int(np.prod(shape)),64),nn.ReLU(),nn.Linear(64,outputs))


def _cnn(shape,outputs):
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(shape[0],32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                         nn.Flatten(),nn.Linear(1024,outputs))


def _transformer(vocab=16):
    import torch
    from torch import nn
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed=nn.Embedding(vocab,16)
            self.position=nn.Parameter(torch.zeros(8,16))
            self.encoder=nn.TransformerEncoderLayer(16,2,32,batch_first=True,dropout=0.)
            self.head=nn.Linear(16,2)
        def forward(self,x):
            return self.head(self.encoder(self.embed(x)+self.position[:x.shape[1]]).mean(dim=1))
    return Model()


def synthetic(seed,root,download):
    rng=np.random.default_rng(110)
    x=rng.normal(size=(256,8)).astype(np.float32)
    y=(x[:,0]+x[:,1]*.8-x[:,2]*.6>0).astype(np.int64)
    return Workload(make_data(x,y,seed,"synthetic_linear_v1","classification",normalize=True),
                    lambda:_mlp((8,),2))


def regression(seed,root,download):
    rng=np.random.default_rng(111)
    x=rng.normal(size=(256,8)).astype(np.float32)
    y=(x@np.arange(1,9,dtype=np.float32)/8+.05*rng.normal(size=len(x))).astype(np.float32)
    return Workload(make_data(x,y,seed,"synthetic_regression_v1","regression",normalize=True),
                    lambda:_mlp((8,),1))


def digits(seed,root,download,architecture="cnn"):
    from sklearn.datasets import load_digits
    d=load_digits()
    x=(d.images[:,None]/16).astype(np.float32); y=d.target.astype(np.int64)
    return Workload(make_data(x,y,seed,"sklearn_digits_v1","classification"),
                    lambda:(_cnn if architecture=="cnn" else _mlp)(x.shape[1:],10))


def wine(seed,root,download):
    from sklearn.datasets import load_wine
    d=load_wine()
    return Workload(make_data(d.data.astype(np.float32),d.target.astype(np.int64),seed,"sklearn_wine_v1",
                              "classification",normalize=True),lambda:_mlp((13,),3))


def sequence(seed,root,download):
    rng=np.random.default_rng(112)
    x=rng.integers(0,16,size=(384,8),dtype=np.int64)
    y=((x[:,0]+x[:,2]+x[:,4])%2).astype(np.int64)
    return Workload(make_data(x,y,seed,"synthetic_sequence_v1","classification"),_transformer)


def vision(seed,root,download,kind):
    from torchvision import datasets
    classes={"mnist":datasets.MNIST,"fashion_mnist":datasets.FashionMNIST,
             "cifar10":datasets.CIFAR10,"cifar100":datasets.CIFAR100}
    cls=classes[kind]
    train=cls(str(root),train=True,download=download)
    test=cls(str(root),train=False,download=download)
    x=np.concatenate([np.asarray(train.data),np.asarray(test.data)])
    y=np.concatenate([np.asarray(train.targets),np.asarray(test.targets)]).astype(np.int64)
    # Keep raw uint8 for content provenance and avoid an extra full normalized copy.
    x=x[:,None] if x.ndim==3 else np.transpose(x,(0,3,1,2))
    outputs=100 if kind=="cifar100" else 10
    data=make_data(x,y,seed,"torchvision_"+kind+"_official_test_v1","classification",
                   official_test=np.arange(len(train),len(x)))
    if kind.startswith("cifar"):
        def model():
            import torch.nn as nn
            from torchvision.models import resnet18
            m=resnet18(num_classes=outputs,weights=None)
            m.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
            m.maxpool=nn.Identity()
            return m
    else:
        def model(): return _cnn(x.shape[1:],outputs)
    return Workload(data,model)


WORKLOADS={"synthetic_mlp":synthetic,"synthetic_regression":regression,
           "digits_cnn":digits,"digits_mlp":lambda *a:digits(*a,architecture="mlp"),
           "wine_mlp":wine,"sequence_transformer":sequence,
           **{name+"_cnn":(lambda *a,kind=name:vision(*a,kind=kind))
              for name in ("mnist","fashion_mnist")},
           **{name+"_resnet18":(lambda *a,kind=name:vision(*a,kind=kind))
              for name in ("cifar10","cifar100")}}


def register_workload(name,factory):
    if name in WORKLOADS or not callable(factory): raise ValueError("duplicate or invalid workload")
    WORKLOADS[name]=factory


def get_workload(name,seed,root="data",download=False):
    if name not in WORKLOADS: raise ValueError("unknown workload")
    return WORKLOADS[name](seed,Path(root),download)
