"""Torch CPU/CUDA minimization without transferring update state to NumPy."""
def minimize_tensor(objective,x0,method="adam",lr=.01,steps=100,device="auto",fused=False):
    import torch
    from .torch_backend import make_optimizer
    if device=="auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    x=torch.nn.Parameter(torch.as_tensor(x0,dtype=torch.float32,device=device).clone())
    options={"fused":True} if fused and method in {"adam","adamw","sgd","gd","momentum","nesterov"} else {}
    opt=make_optimizer([x],method,lr,**options)
    losses=[]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=objective(x)
        if not torch.isfinite(loss): break
        loss.backward(); opt.step()
        losses.append(loss.detach())
    if device.startswith("cuda"): torch.cuda.synchronize()
    return x.detach(),torch.stack(losses) if losses else torch.empty(0,device=device)
