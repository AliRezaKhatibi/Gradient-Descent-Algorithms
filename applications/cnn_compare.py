"""Compare optimizers on a held-out split; optional MNIST download."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from optimization_lab.torch_backend import make_optimizer


def compare_cnn(dataset="digits", epochs=3, seed=42, methods=("sgd","adam","adamw")):
    if dataset=="mnist":
        from torchvision.datasets import MNIST
        train=MNIST("data",train=True,download=True)
        test=MNIST("data",train=False,download=True)
        x_train=train.data[:,None].float()/255; y_train=train.targets
        x_test=test.data[:,None].float()/255; y_test=test.targets
    elif dataset=="digits":
        from sklearn.datasets import load_digits
        d=load_digits()
        x=torch.tensor(d.images[:,None]/16,dtype=torch.float32); y=torch.tensor(d.target)
        perm=np.random.default_rng(seed).permutation(len(y))
        x_train,y_train=x[perm[:1400]],y[perm[:1400]]
        x_test,y_test=x[perm[1400:]],y[perm[1400:]]
    else:
        raise ValueError("dataset must be digits or mnist")
    device="cuda" if torch.cuda.is_available() else "cpu"
    rows={}
    for name in methods:
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                            nn.Flatten(),nn.Linear(256,10)).to(device)
        opt=make_optimizer(model.parameters(),name,lr=.01)
        f=nn.CrossEntropyLoss()
        rng=np.random.default_rng(seed)
        history=[]
        for epoch in range(epochs):
            model.train()
            for batch in np.array_split(rng.permutation(len(y_train)),int(np.ceil(len(y_train)/128))):
                opt.zero_grad()
                loss=f(model(x_train[batch].to(device)),y_train[batch].to(device))
                loss.backward(); opt.step()
            model.eval()
            correct,total_loss=0,0.
            with torch.no_grad():
                for x,y in zip(x_test.split(256),y_test.split(256)):
                    y=y.to(device); p=model(x.to(device))
                    correct+=int((p.argmax(1)==y).sum().item())
                    total_loss+=f(p,y).item()*len(y)
            history.append(dict(epoch=epoch+1,loss=total_loss/len(y_test),accuracy=correct/len(y_test)))
        rows[name]=history
    return dict(dataset=dataset,device=device,seed=seed,learning_rate=.01,results=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--dataset",choices=["digits","mnist"],default="digits")
    p.add_argument("--epochs",type=int,default=3); a=p.parse_args()
    print(json.dumps(compare_cnn(a.dataset,a.epochs),indent=2))
