"""Append-only run archives, environment manifests and validation-only selection."""
from pathlib import Path
import os
import json
import platform
import subprocess
import tempfile
import importlib.metadata
from hashlib import sha256
from dataclasses import asdict
from datetime import datetime,timezone
import numpy as np
from .protocol import canonical,digest,MAXIMIZE
from .optimizers import implementation_fingerprint


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_once(path,value):
    """Atomic create-if-absent; exact identical records may be reused."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    serialized=canonical(value)
    if path.exists():
        if canonical(read(path))!=serialized: raise ValueError(f"immutable record differs: {path.name}")
        return
    fd,tmp=tempfile.mkstemp(prefix=".pending-",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            f.write(serialized+"\n"); f.flush(); os.fsync(f.fileno())
        try: os.link(tmp,path)
        except FileExistsError:
            if canonical(read(path))!=serialized: raise ValueError("concurrent record differs")
    finally:
        os.unlink(tmp)


def environment(p,workload=None):
    import torch
    from optimization_lab import __version__
    packages={}
    for name in ("torch","torchvision","numpy","scipy","scikit-learn","psutil","gradient-optimization-lab","gradient-optimization-native"):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    def git(*args):
        try: return subprocess.check_output(["git",*args],stderr=subprocess.DEVNULL,text=True,timeout=5).strip()
        except (OSError,subprocess.SubprocessError): return None
    package_dir=Path(__file__).resolve().parents[1]
    sources={str(f.relative_to(package_dir)).replace("\\","/"):sha256(f.read_bytes()).hexdigest()
             for f in sorted(package_dir.rglob("*.py"))}
    device=None
    if p.device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
        prop=torch.cuda.get_device_properties(0)
        device=dict(name=prop.name,total_memory=prop.total_memory,capability=list(torch.cuda.get_device_capability(0)))
    import inspect
    model_source=None
    if workload is not None:
        try:
            source=inspect.getsource(workload.model_factory)
            file=inspect.getsourcefile(workload.model_factory)
            if file: source+=Path(file).read_text(encoding="utf-8")
            model_source=sha256(source.encode()).hexdigest()
        except (TypeError,OSError): raise ValueError("model factory must be source-file-backed")
    info=dict(version=__version__,python=platform.python_version(),platform=platform.platform(),
              machine=platform.machine(),cpu=platform.processor(),logical_cores=os.cpu_count(),
              torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
              device=p.device,gpu=device,precision=p.precision,threads=p.threads,
              deterministic=p.deterministic,packages=packages,git_commit=git("rev-parse","HEAD"),
              git_tracked_changes=git("status","--porcelain","--untracked-files=no"),
              source_sha256=digest(sources),model_source_sha256=model_source,
              optimizer_sources={c.optimizer:implementation_fingerprint(c.optimizer) for c in p.candidates})
    info["fingerprint"]=digest(info)
    return info


def run_path(root,phase,candidate,seed):
    return Path(root)/phase/candidate.label/candidate.trial/f"seed-{seed}.json"


def planned_runs(p,candidates,phase):
    """Seed-blocked randomized order avoids systematic method-order drift."""
    seeds=p.tuning_seeds if phase=="tuning" else p.evaluation_seeds
    ordered=sorted(candidates,key=lambda c:(c.label,c.trial))
    for seed in seeds:
        rng=np.random.default_rng(np.random.SeedSequence([seed,p.split_seed,1 if phase=="tuning" else 2]))
        for i in rng.permutation(len(ordered)):
            yield ordered[int(i)],seed


def prepare(root,p,workload):
    root=Path(root)
    write_once(root/"protocol.json",p.to_dict())
    write_once(root/"dataset.json",workload.data.manifest)
    write_once(root/"environment.json",environment(p,workload))


def read_runs(root,p,phase,selected=None,require_complete=True):
    candidates=p.candidates if phase=="tuning" else selected
    seeds=p.tuning_seeds if phase=="tuning" else p.evaluation_seeds
    out=[]
    for candidate in candidates:
        for seed in seeds:
            path=run_path(root,phase,candidate,seed)
            if not path.exists():
                if require_complete: raise ValueError(f"missing run {candidate.label}/{candidate.trial}/{seed}")
            else: out.append(read(path))
    return out


def freeze_selection(root,p,runs):
    """Exactly equal candidate budgets. Winner by mean best validation across all tuning seeds."""
    expected={(c.label,c.trial,s) for c in p.candidates for s in p.tuning_seeds}
    observed={(r["label"],r["trial"],r["seed"]) for r in runs}
    if observed!=expected or len(runs)!=len(expected): raise ValueError("incomplete or duplicate tuning records")
    if any(r["phase"]!="tuning" or r["protocol"]!=p.fingerprint or r.get("test") is not None for r in runs):
        raise ValueError("invalid tuning record or test leakage")
    metrics=[]
    for c in p.candidates:
        group=[r for r in runs if (r["label"],r["trial"])==(c.label,c.trial)]
        valid=[r["best_validation"] for r in group if r["status"] in {"budget","time_limit"} and r.get("best_validation") is not None]
        score=float(np.mean(valid)) if len(valid)==len(group) else None
        metrics.append(dict(label=c.label,trial=c.trial,mean=score,valid=len(valid),planned=len(group)))
    chosen=[]
    for label in sorted({c.label for c in p.candidates}):
        eligible=[r for r in metrics if r["label"]==label and r["mean"] is not None]
        if not eligible: raise ValueError(f"{label} has no valid complete trial")
        best=min(eligible,key=lambda r:((-1 if p.target_metric in MAXIMIZE else 1)*r["mean"],r["trial"]))
        chosen.append(next(c for c in p.candidates if (c.label,c.trial)==(label,best["trial"])))
    # Commit the exact tuning data to the freeze record.
    selection=dict(protocol=p.fingerprint,tuning_digest=digest(sorted(runs,key=lambda r:(r["label"],r["trial"],r["seed"]))),
                   dataset=read(Path(root)/"dataset.json")["fingerprint"],candidates=[asdict(c) for c in chosen],scores=metrics)
    selection["fingerprint"]=digest(selection)
    write_once(Path(root)/"selection.json",selection)
    return tuple(chosen)


def execute(root,p,workload,phase):
    """Resume complete runs only; no silent replacement of prior evidence."""
    from .training import train_run
    prepare(root,p,workload)
    env=read(Path(root)/"environment.json")["fingerprint"]
    if phase not in {"tuning","final","all"}: raise ValueError("invalid phase")
    def run(candidate,seed,stage,index):
        path=run_path(root,stage,candidate,seed)
        def existing_record():
            existing=read(path)
            if (existing["protocol"],existing["dataset"],existing["environment"],existing["phase"],
                existing["label"],existing["trial"],existing["seed"])!=(p.fingerprint,workload.data.manifest["fingerprint"],
                    env,stage,candidate.label,candidate.trial,seed):
                raise ValueError("run identity mismatch")
            if existing["planned_order"]!=index: raise ValueError("run order mismatch")
            return existing
        if path.exists(): return existing_record()
        path.parent.mkdir(parents=True,exist_ok=True)
        lock=path.with_suffix(".lock")
        # Exclusive claim avoids duplicate final test access.
        with lock.open("x") as f: f.write(str(os.getpid()))
        try:
            if path.exists(): return existing_record()
            if stage=="final":
                # Crash after claiming a final run is not silently retried:
                # it may already have inspected the held-out test.
                receipt=path.with_suffix(".attempt")
                if receipt.exists(): raise ValueError("incomplete final attempt; do not silently repeat held-out test")
                write_once(receipt,dict(protocol=p.fingerprint,seed=seed,label=candidate.label,trial=candidate.trial))
            started=datetime.now(timezone.utc).isoformat()
            try:
                result=train_run(p,workload,candidate,seed,stage,
                    checkpoint_path=path.with_suffix(".npz") if stage=="final" and p.persist_checkpoints else None)
            except Exception as exc:
                result=dict(protocol=p.fingerprint,dataset=workload.data.manifest["fingerprint"],phase=stage,
                            label=candidate.label,trial=candidate.trial,seed=seed,optimizer=candidate.optimizer,
                            status="error",error_type=type(exc).__name__,error=str(exc),test=None,
                            best_validation=None,events=[])
            result["environment"]=env
            result["planned_order"]=index
            result["started_utc"]=started
            if stage=="final":
                result["selection"]=read(Path(root)/"selection.json")["fingerprint"]
            write_once(path,result)
            return result
        finally:
            lock.unlink()
    if phase in {"tuning","all"}:
        plan=list(planned_runs(p,p.candidates,"tuning"))
        write_once(Path(root)/"tuning-plan.json",[dict(label=c.label,trial=c.trial,seed=s) for c,s in plan])
        for index,(c,seed) in enumerate(plan): run(c,seed,"tuning",index)
    tuning=read_runs(root,p,"tuning")
    from .audit import validate_runs
    validate_runs(root,p,"tuning",tuning,p.candidates)
    selected=freeze_selection(root,p,tuning)
    if phase in {"final","all"}:
        plan=list(planned_runs(p,selected,"final"))
        write_once(Path(root)/"final-plan.json",[dict(label=c.label,trial=c.trial,seed=s) for c,s in plan])
        for index,(c,seed) in enumerate(plan): run(c,seed,"final",index)
        validate_runs(root,p,"final",read_runs(root,p,"final",selected),selected,read(Path(root)/"selection.json")["fingerprint"])
    return selected
