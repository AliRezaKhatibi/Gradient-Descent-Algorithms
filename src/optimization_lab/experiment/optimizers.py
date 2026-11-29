"""Local optimizer factory registry and optional official Torch Muon adapter."""
import hashlib
import inspect
from pathlib import Path

_CUSTOM={}


def register_optimizer(name,factory):
    if name in _CUSTOM or name in BASELINES or not callable(factory):
        raise ValueError("duplicate or invalid optimizer")
    _CUSTOM[name]=factory


BASELINES={"sgd","momentum","nesterov","adam","adamw","adagrad","adadelta",
           "rmsprop","adamax","radam","nadam","amsgrad","lion","muon","adabelief","yogi"}


class Composite:
    """Composite optimizers share one scheduler-facing param_groups view."""
    def __init__(self,optimizers):
        self.optimizers=optimizers
        self.param_groups=[g for o in optimizers for g in o.param_groups]
    def zero_grad(self,set_to_none=True):
        for o in self.optimizers: o.zero_grad(set_to_none=set_to_none)
    def step(self):
        for o in self.optimizers: o.step()
    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]


def build_optimizer(name,model,lr,kwargs):
    import torch
    from optimization_lab.torch_backend import make_optimizer
    kwargs=dict(kwargs)
    if name in _CUSTOM: return _CUSTOM[name](model,lr,kwargs)
    if name=="amsgrad":
        return torch.optim.Adam(model.parameters(),lr=lr,amsgrad=True,**kwargs)
    if name in {"adabelief","yogi"}:
        # Matches the fixed-beta NumPy reference convention in advanced.py.
        class Adaptive(torch.optim.Optimizer):
            def __init__(self,params,lr,betas=(.9,.999),eps=1e-8,weight_decay=0.):
                if not (lr>0 and all(0<=b<1 for b in betas) and eps>0 and weight_decay>=0):
                    raise ValueError("invalid adaptive parameters")
                super().__init__(params,dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay))
            @torch.no_grad()
            def step(self,closure=None):
                for group in self.param_groups:
                    b1,b2=group["betas"]
                    for p in group["params"]:
                        if p.grad is None: continue
                        g=p.grad.add(p,alpha=group["weight_decay"]) if group["weight_decay"] else p.grad
                        st=self.state[p]
                        if not st: st.update(t=0,m=torch.zeros_like(p),v=torch.zeros_like(p))
                        st["t"]+=1; t=st["t"]; m,v=st["m"],st["v"]
                        m.mul_(b1).add_(g,alpha=1-b1)
                        square=(g-m).square() if name=="adabelief" else g.square()
                        if name=="yogi": v.add_((square-v).sign()*square,alpha=1-b2)
                        else: v.mul_(b2).add_(square,alpha=1-b2)
                        p.addcdiv_(m/(1-b1**t),(v/(1-b2**t)).sqrt().add_(group["eps"]),value=-group["lr"])
        return Adaptive(model.parameters(),lr,**kwargs)
    if name=="lion":
        # Sign of interpolated momentum; real decoupled decay.
        class Lion(torch.optim.Optimizer):
            def __init__(self,params,lr,betas=(.9,.99),weight_decay=0.):
                if not (lr>0 and all(0<=b<1 for b in betas) and weight_decay>=0): raise ValueError("invalid Lion parameters")
                super().__init__(params,dict(lr=lr,betas=betas,weight_decay=weight_decay))
            @torch.no_grad()
            def step(self,closure=None):
                for group in self.param_groups:
                    b1,b2=group["betas"]; rate=group["lr"]
                    for p in group["params"]:
                        if p.grad is None: continue
                        g=p.grad
                        m=self.state[p].setdefault("m",torch.zeros_like(p))
                        p.mul_(1-rate*group["weight_decay"])
                        p.add_((b1*m+(1-b1)*g).sign(),alpha=-rate)
                        m.mul_(b2).add_(g,alpha=1-b2)
        return Lion(model.parameters(),lr,**kwargs)
    if name=="muon":
        if not hasattr(torch.optim,"Muon"): raise RuntimeError("official torch.optim.Muon unavailable in this Torch version")
        aux_lr=kwargs.pop("aux_lr",lr)
        aux_wd=kwargs.pop("aux_weight_decay",.01)
        # 2-D matrices only; all vectors, conv kernels and embedding tables use AdamW.
        embedding_ids={id(p) for m in model.modules() if isinstance(m,torch.nn.Embedding) for p in m.parameters(recurse=False)}
        matrix=[]; other=[]
        for p in model.parameters():
            if p.requires_grad:
                (matrix if p.ndim==2 and id(p) not in embedding_ids else other).append(p)
        if not matrix: raise ValueError("Muon requires at least one supported matrix")
        opts=[torch.optim.Muon(matrix,lr=lr,**kwargs)]
        if other: opts.append(torch.optim.AdamW(other,lr=aux_lr,weight_decay=aux_wd))
        return Composite(opts)
    if name not in BASELINES: raise ValueError("unknown optimizer")
    return make_optimizer(model.parameters(),name,lr,**kwargs)


def implementation_fingerprint(name):
    """Record custom factory source digest; package version is separately recorded."""
    f=_CUSTOM.get(name,build_optimizer)
    try:
        source=inspect.getsource(f)
        path=inspect.getsourcefile(f)
        if path: source+=Path(path).read_text(encoding="utf-8")
    except (OSError,TypeError): raise ValueError("provide a source-file-backed optimizer factory for reproducibility")
    return hashlib.sha256(source.encode()).hexdigest()
