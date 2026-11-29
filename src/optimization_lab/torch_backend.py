"""Use torch.optim directly for device-resident gradients and model state."""


def make_optimizer(parameters, name="adam", lr=.001, **kwargs):
    import torch
    names = {"gd":torch.optim.SGD, "sgd":torch.optim.SGD,
             "momentum":torch.optim.SGD, "nesterov":torch.optim.SGD,
             "adam":torch.optim.Adam, "adamw":torch.optim.AdamW,
             "adagrad":torch.optim.Adagrad, "adadelta":torch.optim.Adadelta,
             "rmsprop":torch.optim.RMSprop, "adamax":torch.optim.Adamax,
             "radam":torch.optim.RAdam, "nadam":torch.optim.NAdam,
             "lbfgs":torch.optim.LBFGS}
    if name not in names:
        raise ValueError("unsupported Torch optimizer")
    if name in {"momentum","nesterov"}:
        kwargs.setdefault("momentum",.9)
        kwargs.setdefault("nesterov",name=="nesterov")
    return names[name](parameters,lr=lr,**kwargs)
