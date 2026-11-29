"""Fail-closed structural audit of paired experiment archives."""
from pathlib import Path
from hashlib import sha256
import math
import numpy as np
from .data import audit_splits
from .archive import read,read_runs,freeze_selection,run_path,planned_runs
from .protocol import load_protocol,digest,Candidate,MAXIMIZE
from .training import batch_stream,hit,CLASSIFICATION_METRICS,REGRESSION_METRICS,file_hash,checkpoint_model_hash


def validate_manifest(manifest):
    body=dict(manifest); expected=body.pop("fingerprint")
    if digest(body)!=expected: raise ValueError("dataset fingerprint mismatch")
    audit=audit_splits(body["partitions"],body["group_ids"],body["content_sha256"],body["sample_count"])
    if audit!=body["audit"]: raise ValueError("dataset audit mismatch")
    if body["normalization"] is not None and body["normalization"]["fit_partition"]!="train":
        raise ValueError("normalization leakage")
    if body["task"]=="classification":
        counts=body["class_counts"]
        classes=set(counts["train"])
        for name,indices in body["partitions"].items():
            if set(counts[name])!=classes or any(type(v) is not int or v<=0 for v in counts[name].values()) or sum(counts[name].values())!=len(indices):
                raise ValueError("class count manifest mismatch")
    return audit


def validate_runs(root,p,phase,runs,candidates,selection=None):
    manifest=read(Path(root)/"dataset.json"); env=read(Path(root)/"environment.json")
    validate_manifest(manifest)
    d=manifest["fingerprint"]
    e=dict(env); fingerprint=e.pop("fingerprint")
    if digest(e)!=fingerprint: raise ValueError("environment fingerprint mismatch")
    seeds=p.tuning_seeds if phase=="tuning" else p.evaluation_seeds
    expected={(c.label,c.trial,s):c for c in candidates for s in seeds}
    planned=list(planned_runs(p,candidates,phase))
    if read(Path(root)/(phase+"-plan.json"))!=[dict(label=c.label,trial=c.trial,seed=s) for c,s in planned]:
        raise ValueError("run plan mismatch")
    sequence={(c.label,c.trial,s):i for i,(c,s) in enumerate(planned)}
    if len(runs)!=len(expected): raise ValueError("wrong run count")
    seen=set(); initials={}; failed=0
    ntrain=len(manifest["partitions"]["train"])
    for r in runs:
        key=(r["label"],r["trial"],r["seed"])
        if key in seen or key not in expected: raise ValueError("unexpected or duplicate run")
        seen.add(key); c=expected[key]
        if r["planned_order"]!=sequence[key]: raise ValueError("run order mismatch")
        if (r["protocol"],r["dataset"],r["environment"],r["phase"],r["optimizer"])!=(p.fingerprint,d,fingerprint,phase,c.optimizer):
            raise ValueError("run provenance mismatch")
        if phase=="tuning" and r.get("test") is not None: raise ValueError("test leakage in tuning")
        if phase=="final" and r.get("selection")!=selection: raise ValueError("unfrozen selection")
        if phase=="final":
            receipt=read(run_path(root,"final",c,r["seed"]).with_suffix(".attempt"))
            if receipt!=dict(protocol=p.fingerprint,seed=r["seed"],label=c.label,trial=c.trial):
                raise ValueError("final attempt receipt mismatch")
        if r["status"]=="error":
            if r.get("test") is not None or r["events"] or not r["error_type"]: raise ValueError("bad failed run record")
            failed+=1; continue
        if r["status"] not in {"budget","time_limit","nonfinite"}: raise ValueError("invalid status")
        if r["optimizer_implementation"]!=env["optimizer_sources"][c.optimizer]: raise ValueError("optimizer implementation changed")
        seed=r["seed"]
        if seed in initials and initials[seed]!=r["initial_model_sha256"]: raise ValueError("paired initialization differs")
        initials[seed]=r["initial_model_sha256"]
        max_steps=p.max_examples//p.batch_size if p.budget=="examples" else p.max_steps
        steps=r["steps"]
        if type(steps) is not int or not 0<=steps<=max_steps or r["examples"]!=steps*p.batch_size:
            raise ValueError("invalid update/example budget")
        if r["status"]=="budget" and p.budget!="time" and steps!=max_steps: raise ValueError("early incomplete budget")
        if r["attempted_examples"] not in (r["examples"],r["examples"]+p.batch_size): raise ValueError("bad attempted count")
        stream=sha256(); generator=batch_stream(ntrain,p.batch_size,seed)
        for _ in range(steps): stream.update(np.asarray(next(generator),dtype="<i8").tobytes())
        if stream.hexdigest()!=r["batch_stream_sha256"]: raise ValueError("batch order mismatch")
        events=r["events"]
        if not events or events[0]["step"]!=0 or events[-1]["step"]!=steps:
            raise ValueError("missing initial or final event")
        schedule=[0]+list(range(p.eval_every,steps+1,p.eval_every))
        if schedule[-1]!=steps: schedule.append(steps)
        if [event["step"] for event in events]!=schedule: raise ValueError("missing scheduled validation")
        if not math.isfinite(r["elapsed_seconds"]) or r["elapsed_seconds"]<0: raise ValueError("invalid runtime")
        best=None; best_step=None; first=None; prior_step=-1; prior_time=-1
        for event in events:
            if event["step"]<=prior_step or event["seconds"]<prior_time or event["seconds"]>r["elapsed_seconds"]:
                raise ValueError("unordered trajectory")
            if event["examples"]!=event["step"]*p.batch_size or not math.isfinite(event["seconds"]):
                raise ValueError("bad event budget")
            if event["step"] not in (0,steps) and event["step"]%p.eval_every: raise ValueError("nonprotocol validation")
            if set(event["validation"])!=(CLASSIFICATION_METRICS if manifest["task"]=="classification" else REGRESSION_METRICS):
                raise ValueError("unexpected metric or test data in trajectory")
            if event["train_batches"]!=event["step"]-max(prior_step,0) or (event["train_batches"]==0)!=(event["train_loss_mean"] is None):
                raise ValueError("training log budget mismatch")
            for name,value in event["validation"].items():
                if value is not None and (not math.isfinite(value) or value<0 or name in MAXIMIZE and value>1):
                    raise ValueError("invalid metric")
            v=event["validation"][p.target_metric]
            if p.budget!="time" or event["seconds"]<=p.max_seconds:
                if hit(p.target_metric,p.target,v) and first is None:
                    first={k:event[k] for k in ("step","examples","seconds")}
                if v is not None and (best is None or (v>best if p.target_metric in MAXIMIZE else v<best)):
                    best=v; best_step=event["step"]
            prior_step=event["step"]; prior_time=event["seconds"]
        if first!=r["target_hit"] or best!=r["best_validation"] or best_step!=r["best_step"]:
            raise ValueError("target or validation selection mismatch")
        if phase=="final":
            valid=r["status"]!="nonfinite" and best is not None
            if valid!=(r["test"] is not None): raise ValueError("missing or invalid final test evaluation")
            if valid!=(isinstance(r["test_checkpoint_sha256"],str) and len(r["test_checkpoint_sha256"])==64):
                raise ValueError("missing test checkpoint fingerprint")
            if valid and p.persist_checkpoints:
                path=run_path(root,"final",c,r["seed"]).with_suffix(".npz")
                if file_hash(path)!=r["checkpoint_file_sha256"] or checkpoint_model_hash(path)!=r["test_checkpoint_sha256"]:
                    raise ValueError("checkpoint evidence mismatch")
            if valid:
                if set(r["test"])!=set(events[0]["validation"]): raise ValueError("invalid test metric fields")
                for name,value in r["test"].items():
                    if value is not None and (not math.isfinite(value) or value<0 or name in MAXIMIZE and value>1):
                        raise ValueError("invalid test metric")
        if r["status"]=="nonfinite": failed+=1
    return dict(expected=len(expected),observed=len(runs),failed=failed,paired_initialization=True,batch_stream_verified=True)


def audit_archive(root,require_final=True):
    root=Path(root); p=load_protocol(root/"protocol.json")
    dataset=read(root/"dataset.json"); leakage=validate_manifest(dataset)
    tune=read_runs(root,p,"tuning")
    tuning=validate_runs(root,p,"tuning",tune,p.candidates)
    # Recompute, then compare to the immutable selection record.
    if not (root/"selection.json").exists(): raise ValueError("missing selection")
    selected=freeze_selection(root,p,tune)
    frozen=read(root/"selection.json")
    final_paths={run_path(root,"final",c,s) for c in selected for s in p.evaluation_seeds}
    tune_paths={run_path(root,"tuning",c,s) for c in p.candidates for s in p.tuning_seeds}
    if set((root/"tuning").rglob("*.json"))!=tune_paths: raise ValueError("unexpected tuning run files")
    observed=set((root/"final").rglob("*.json"))
    if not observed<=final_paths: raise ValueError("unexpected final run files")
    final=None
    if require_final or observed==final_paths:
        rows=read_runs(root,p,"final",selected)
        final=validate_runs(root,p,"final",rows,selected,frozen["fingerprint"])
    return dict(protocol=p.fingerprint,dataset=dataset["fingerprint"],leakage=leakage,tuning=tuning,final=final,
                selection=frozen["fingerprint"],status="PASS" if final else "TUNING_PASS")
