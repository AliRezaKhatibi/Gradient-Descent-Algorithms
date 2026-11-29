"""Paired numerical benchmark with disjoint tuning/evaluation starts."""
from pathlib import Path
from time import perf_counter
import numpy as np
from optimization_lab import Optimizer
from optimization_lab.suite import SUITE
from optimization_lab.core import METHODS
from .protocol import digest
from .data import array_hash
from .archive import write_once,read


def _run(case,candidate,seed,steps,interval,backend):
    f=SUITE[case["function"]]
    x=np.random.default_rng(seed).uniform(-1,1,case["dimension"])
    o=Optimizer(x,candidate["optimizer"],lr=candidate["lr"],backend=backend,**candidate.get("kwargs",{}))
    events=[]; first=None; status="budget"; t=perf_counter(); evaluations=0
    for i in range(steps+1):
        if i%interval==0 or i==steps:
            value=float(f.fun(o.x)); elapsed=perf_counter()-t
            finite=np.isfinite(value)
            events.append(dict(step=i,seconds=elapsed,loss=value if finite else None))
            if not finite: status="nonfinite"; break
            if value<=case["target"] and first is None: first=dict(step=i,seconds=elapsed)
        if i==steps: break
        g=f.grad(o.gradient_point())
        evaluations+=1
        if not np.isfinite(g).all(): status="nonfinite"; break
        o.step(g)
    return dict(case=case["name"],label=candidate["label"],trial=candidate["trial"],seed=seed,
                initial_sha256=array_hash(x),gradient_evaluations=evaluations,updates=o.t,objective_evaluations=len(events),status=status,events=events,
                target_hit=first,final_loss=events[-1]["loss"],seconds=perf_counter()-t)


def numeric_campaign(spec,output):
    """No held-out dataset: distinct starts select hyperparameters then assess them."""
    from .protocol import _identifier
    from .archive import environment
    required={"cases","candidates","tuning_seeds","evaluation_seeds","steps","eval_every","backend"}
    if set(spec)!=required: raise ValueError("numeric spec fields differ")
    tune,final=spec["tuning_seeds"],spec["evaluation_seeds"]
    if not tune or not final or set(tune)&set(final) or len(set(tune))!=len(tune) or len(set(final))!=len(final):
        raise ValueError("disjoint unique seed lists required")
    if any(type(s) is not int or s<0 for s in tune+final): raise ValueError("invalid seeds")
    if spec["backend"] not in {"numpy","rust"} or not 1<=spec["eval_every"]<=spec["steps"]:
        raise ValueError("explicit common backend and positive budget required")
    labels={}; keys=set()
    for c in spec["candidates"]:
        _identifier(c["label"]); _identifier(c["trial"])
        if c["optimizer"] not in METHODS or (c["label"],c["trial"]) in keys or not np.isfinite(c["lr"]) or c["lr"]<=0:
            raise ValueError("invalid numeric candidate")
        keys.add((c["label"],c["trial"])); labels[c["label"]]=labels.get(c["label"],0)+1
    if len(labels)<2 or len(set(labels.values()))!=1: raise ValueError("unequal candidate budget")
    names=set()
    for case in spec["cases"]:
        _identifier(case["name"])
        if case["name"] in names or case["function"] not in SUITE or case["function"]=="saddle" or not np.isfinite(case["target"]):
            raise ValueError("invalid benchmark case")
        if case["dimension"]!=2 and case["function"] not in {"sphere","rosenbrock","ellipsoid","rastrigin","ackley","quartic","griewank","dixon_price","styblinski_tang","log_cosh","double_well","sextic"}:
            raise ValueError("function requires dimension two")
        if type(case["dimension"]) is not int or case["dimension"]<2: raise ValueError("invalid dimension")
        names.add(case["name"])
    if not names: raise ValueError("no cases")
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if (output/"results.json").exists(): raise ValueError("numeric result already exists")
    write_once(output/"protocol.json",spec)
    import platform,sys
    from optimization_lab import __version__
    from optimization_lab.advisor import hardware
    write_once(output/"environment.json",dict(python=sys.version,numpy=np.__version__,version=__version__,platform=platform.platform(),hardware=hardware()))
    rows=[]; selection=[]
    for case in spec["cases"]:
        dev=[_run(case,c,s,spec["steps"],spec["eval_every"],spec["backend"]) for c in spec["candidates"] for s in tune]
        for label in labels:
            eligible=[]
            for c in spec["candidates"]:
                if c["label"]!=label: continue
                group=[r for r in dev if r["label"]==label and r["trial"]==c["trial"]]
                if all(r["status"]=="budget" and r["final_loss"] is not None for r in group):
                    eligible.append((float(np.mean([r["final_loss"] for r in group])),c["trial"],c))
            if not eligible: raise ValueError("no valid numeric tuning trial")
            winner=min(eligible,key=lambda v:v[:2])[2]
            selection.append(dict(case=case["name"],candidate=winner))
        rows.extend(dict(phase="tuning",**r) for r in dev)
    freeze=dict(protocol=digest(spec),tuning_digest=digest(rows),selection=selection)
    write_once(output/"selection.json",freeze)
    for selected in selection:
        case=next(c for c in spec["cases"] if c["name"]==selected["case"])
        rows.extend(dict(phase="final",**_run(case,selected["candidate"],seed,spec["steps"],spec["eval_every"],spec["backend"])) for seed in final)
    initial={}
    for row in rows:
        key=(row["case"],row["seed"]); previous=initial.setdefault(key,row["initial_sha256"])
        if previous!=row["initial_sha256"]: raise AssertionError("unpaired start")
        if row["status"]=="budget" and row["gradient_evaluations"]!=spec["steps"]: raise AssertionError("wrong budget")
    result=dict(protocol=digest(spec),rows=rows,selection=selection)
    write_once(output/"results.json",result)
    return result
