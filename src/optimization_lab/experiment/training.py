"""Deterministic paired training runs with explicit validation/test boundaries."""
from hashlib import sha256
from time import perf_counter
import math
import random
import numpy as np
from .data import array_hash
from .optimizers import build_optimizer, implementation_fingerprint, Composite
from .protocol import MAXIMIZE
from pathlib import Path
import os
import tempfile

CLASSIFICATION_METRICS={"loss","accuracy","macro_f1","balanced_accuracy","macro_precision","macro_recall"}
REGRESSION_METRICS={"loss","mae","rmse"}


def configure(seed,p):
    import os
    if p.device=="cuda" and p.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(p.threads)
    torch.use_deterministic_algorithms(p.deterministic)
    torch.backends.cudnn.deterministic=p.deterministic
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if p.device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; no silent CPU fallback")
        torch.cuda.manual_seed_all(seed)


def model_hash(model):
    h=sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()); h.update(array_hash(value.detach().cpu().numpy()).encode())
    return h.hexdigest()


def file_hash(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def save_model_state(path,state):
    """Atomic pickle-free inference weights, never overwrite existing evidence."""
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix=".model-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            np.savez_compressed(f,**{k:v.detach().cpu().numpy() for k,v in state.items()})
            f.flush(); os.fsync(f.fileno())
        os.link(tmp,path)
    finally: os.unlink(tmp)
    return file_hash(path)


def checkpoint_model_hash(path):
    h=sha256()
    with np.load(path,allow_pickle=False) as states:
        for name in states.files:
            h.update(name.encode()); h.update(array_hash(states[name]).encode())
    return h.hexdigest()


def batch_stream(n,batch_size,seed):
    """Same independent RNG and exact full-batch order for every paired run."""
    if n<batch_size: raise ValueError("training split smaller than batch")
    rng=np.random.default_rng(np.random.SeedSequence([seed,1729]))
    # Remainder is intentionally dropped each shuffled epoch, consistently.
    while True:
        perm=rng.permutation(n)
        for i in range(0,n-batch_size+1,batch_size):
            yield perm[i:i+batch_size]


def state_bytes(optimizer):
    import torch
    # State dict includes metadata and IDs; count unique storage for tensor state.
    seen=set()
    def count(value):
        if isinstance(value,torch.Tensor):
            storage=value.untyped_storage(); key=(str(value.device),storage.data_ptr())
            if key in seen: return 0
            seen.add(key); return storage.nbytes()
        if isinstance(value,dict): return sum(count(v) for v in value.values())
        if isinstance(value,(tuple,list)): return sum(count(v) for v in value)
        return 0
    return count(optimizer.state_dict())


def _tensor(x,device):
    import torch
    t=torch.as_tensor(x,device=device)
    return t.float()/255 if t.dtype==torch.uint8 else t


def evaluate(model,x,y,task,device,batch_size):
    import torch
    import torch.nn.functional as F
    model.eval()
    loss=0.; correct=0; absolute=0.; n=len(y); confusion=None
    with torch.no_grad():
        for i in range(0,n,batch_size):
            a=_tensor(x[i:i+batch_size],device)
            b=torch.as_tensor(y[i:i+batch_size],device=device)
            pred=model(a)
            if not bool(torch.isfinite(pred).all()):
                return {k:None for k in (CLASSIFICATION_METRICS if task=="classification" else REGRESSION_METRICS)}
            if task=="classification":
                loss+=float(F.cross_entropy(pred.float(),b.long(),reduction="sum").item())
                prediction=pred.argmax(1); correct+=int((prediction==b).sum().item())
                k=pred.shape[1]
                cm=torch.bincount(b.long()*k+prediction,minlength=k*k).reshape(k,k).cpu().numpy()
                confusion=cm if confusion is None else confusion+cm
            else:
                error=pred.flatten().float()-b.float().flatten()
                loss+=float((error*error).sum().item()); absolute+=float(error.abs().sum().item())
    if task=="classification":
        tp=confusion.diagonal().astype(float)
        precision=tp/np.maximum(confusion.sum(0),1)
        recall=tp/np.maximum(confusion.sum(1),1)
        f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=precision+recall>0)
        result=dict(loss=loss/n,accuracy=correct/n,macro_f1=float(f1.mean()),balanced_accuracy=float(recall.mean()),
                    macro_precision=float(precision.mean()),macro_recall=float(recall.mean()))
    else: result={"loss":loss/n,"mae":absolute/n,"rmse":math.sqrt(loss/n)}
    return {k:float(v) if math.isfinite(v) else None for k,v in result.items()}


def hit(metric,target,value):
    return value is not None and (value>=target if metric in MAXIMIZE else value<=target)


def train_run(p,workload,candidate,seed,phase,checkpoint_path=None):
    """One run. Only a final run invokes test evaluation, once, after training."""
    import torch
    import torch.nn.functional as F
    if phase not in {"tuning","final"}: raise ValueError("invalid phase")
    expected=p.tuning_seeds if phase=="tuning" else p.evaluation_seeds
    if seed not in expected: raise ValueError("seed belongs to a different phase")
    data=workload.data
    if p.target_metric not in (CLASSIFICATION_METRICS if data.task=="classification" else REGRESSION_METRICS):
        raise ValueError("target metric does not match task")
    configure(seed,p)
    model=workload.model_factory().to(p.device)
    initial=model_hash(model); parameter_count=sum(v.numel() for v in model.parameters())
    optimizer=build_optimizer(candidate.optimizer,model,candidate.lr,candidate.kwargs)
    if isinstance(optimizer,Composite) and p.precision=="fp16":
        raise ValueError("fp16 composite scaling is unsupported")
    train_x,train_y=data.subset("train"); val_x,val_y=data.subset("validation")
    batches=batch_stream(len(train_y),p.batch_size,seed)
    limit=p.max_examples//p.batch_size if p.budget=="examples" else p.max_steps
    init_lrs=[g["lr"] for g in optimizer.param_groups]
    events=[]; first_hit=None; steps=0; examples=0; attempted_examples=0; status="budget"; optimizer_seconds=0.; optimizer_calls=0
    stream=sha256()
    best=None; best_state=None; best_step=None; train_sum=0.; train_count=0
    use_cuda=p.device=="cuda"
    sync=torch.cuda.synchronize if use_cuda else lambda:None
    autocast_dtype=torch.bfloat16 if p.precision=="bf16" else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=True) if p.precision=="fp16" else None
    try:
        import psutil
        proc=psutil.Process(); rss=lambda:proc.memory_info().rss
    except ImportError: rss=lambda:0
    peak_rss=rss()
    if use_cuda: torch.cuda.reset_peak_memory_stats()
    sync(); start=perf_counter()
    def validate():
        nonlocal first_hit,best,best_state,best_step,peak_rss,train_sum,train_count
        metrics=evaluate(model,val_x,val_y,data.task,p.device,p.batch_size)
        sync()
        elapsed=perf_counter()-start
        event=dict(step=steps,examples=examples,seconds=elapsed,validation=metrics,
                   train_loss_mean=train_sum/train_count if train_count else None,train_batches=train_count)
        train_sum=0.; train_count=0
        events.append(event); peak_rss=max(peak_rss,rss())
        value=metrics[p.target_metric]
        if first_hit is None and hit(p.target_metric,p.target,value) and (p.budget!="time" or elapsed<=p.max_seconds):
            first_hit={"step":steps,"examples":examples,"seconds":elapsed}
        if value is not None and (p.budget!="time" or elapsed<=p.max_seconds) and (best is None or (value>best if p.target_metric in MAXIMIZE else value<best)):
            best=value; best_step=steps
            # Validation-selected checkpoint, on CPU; no test metric inspected.
            if phase=="final": best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    validate()
    for i in range(limit):
        if p.budget=="time" and perf_counter()-start>=p.max_seconds: break
        model.train()
        ix=next(batches)
        attempted_examples+=len(ix)
        a=_tensor(train_x[ix],p.device); b=torch.as_tensor(train_y[ix],device=p.device)
        if p.scheduler=="cosine":
            factor=.5*(1+math.cos(math.pi*i/limit))
            for group,base in zip(optimizer.param_groups,init_lrs): group["lr"]=base*factor
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(p.device,dtype=autocast_dtype,enabled=p.precision!="fp32"):
            pred=model(a)
            loss=F.cross_entropy(pred.float(),b.long()) if data.task=="classification" else F.mse_loss(pred.flatten().float(),b.float().flatten())
        if not bool(torch.isfinite(loss)): status="nonfinite"; break
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        else: loss.backward()
        finite=all(bool(torch.isfinite(v.grad).all()) for v in model.parameters() if v.grad is not None)
        if not finite:
            status="nonfinite"; break
        if p.clip_norm is not None: torch.nn.utils.clip_grad_norm_(model.parameters(),p.clip_norm)
        if p.profile_optimizer: sync(); t=perf_counter()
        if scaler is not None: scaler.step(optimizer); scaler.update()
        else: optimizer.step()
        if p.profile_optimizer: sync(); optimizer_seconds+=perf_counter()-t; optimizer_calls+=1
        stream.update(np.asarray(ix,dtype="<i8").tobytes())
        train_sum+=float(loss.detach().item()); train_count+=1
        steps+=1; examples+=len(ix); peak_rss=max(peak_rss,rss())
        if steps%p.eval_every==0: validate()
        if events[-1]["validation"][p.target_metric] is None:
            status="nonfinite"; break
        if p.budget=="time":
            sync()
            if perf_counter()-start>=p.max_seconds: break
    if events[-1]["step"]!=steps: validate()
    sync(); elapsed=perf_counter()-start
    if events[-1]["validation"][p.target_metric] is None: status="nonfinite"
    if p.budget=="time" and elapsed>p.max_seconds and status=="budget": status="time_limit"
    resources=dict(rss_peak_sampled_bytes=peak_rss,optimizer_state_bytes=state_bytes(optimizer),parameters=parameter_count,
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if use_cuda else None,
                   cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if use_cuda else None,
                   optimizer_seconds=optimizer_seconds if p.profile_optimizer else None,optimizer_profiled_calls=optimizer_calls)
    result=dict(phase=phase,protocol=p.fingerprint,dataset=data.manifest["fingerprint"],label=candidate.label,trial=candidate.trial,
                optimizer=candidate.optimizer,optimizer_implementation=implementation_fingerprint(candidate.optimizer),
                seed=seed,initial_model_sha256=initial,batch_stream_sha256=stream.hexdigest(),steps=steps,examples=examples,
                attempted_examples=attempted_examples,
                elapsed_seconds=elapsed,status=status,events=events,target_hit=first_hit,best_validation=best,
                best_step=best_step,resources=resources,test=None,end_model_sha256=model_hash(model),
                test_checkpoint_sha256=None,checkpoint_file_sha256=None)
    if phase=="final" and best_state is not None and status!="nonfinite":
        model.load_state_dict(best_state)
        result["test_checkpoint_sha256"]=model_hash(model)
        if checkpoint_path is not None:
            result["checkpoint_file_sha256"]=save_model_state(checkpoint_path,model.state_dict())
        test_x,test_y=data.subset("test")
        result["test"]=evaluate(model,test_x,test_y,data.task,p.device,p.batch_size)
    return result
