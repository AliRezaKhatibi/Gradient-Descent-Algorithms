"""Repeated experiments, hyperparameter search, sensitivity maps and export."""
from time import perf_counter
from pathlib import Path
import csv
import json
import numpy as np
from .core import minimize


def repeated(fun,grad,dimension,methods=("adam","gd"),rates=(.01,.05),seeds=(42,43,44),steps=100):
    rows=[]
    for seed in seeds:
        start=np.random.default_rng(seed).normal(size=dimension)
        for method in methods:
            for lr in rates:
                t=perf_counter()
                r=minimize(fun,grad,start,method=method,lr=lr,steps=steps)
                rows.append(dict(seed=int(seed),method=method,lr=float(lr),loss=float(r.losses[-1]),
                                 start_loss=float(r.losses[0]),steps=r.steps,gradient_evaluations=r.gradient_evaluations,
                                 mean_trajectory_loss=float(np.mean(r.losses)),
                                 seconds=perf_counter()-t,status=r.status,backend=r.backend))
    return rows


def summarize(rows):
    groups={}
    for row in rows: groups.setdefault((row["method"],row["lr"]),[]).append(row)
    results=[]
    for (method,lr),group in groups.items():
        valid=[r["loss"] for r in group if np.isfinite(r["loss"]) and r["status"]!="nonfinite"]
        results.append(dict(method=method,lr=lr,n=len(group),valid=len(valid),
                            mean=float(np.mean(valid)) if valid else None,
                            std=float(np.std(valid,ddof=1)) if len(valid)>1 else 0. if valid else None,
                            median_seconds=float(np.median([r["seconds"] for r in group]))))
    return sorted(results,key=lambda r:(r["valid"]!=r["n"],r["mean"] if r["mean"] is not None else np.inf))


def tune(fun,grad,dimension,methods=("adam","gd"),rates=(.001,.01,.1),seeds=(42,43,44),steps=100):
    rows=repeated(fun,grad,dimension,methods,rates,seeds,steps)
    summary=summarize(rows)
    return dict(best=summary[0] if summary else None,summary=summary,runs=rows)


def sensitivity(fun,grad,initial,method,rates,steps=100):
    return np.array([minimize(fun,grad,initial,method=method,lr=float(rate),steps=steps).losses[-1] for rate in rates])


def paired_comparison(rows,left,right,seed=42):
    """Paired terminal-loss difference and bootstrap CI; matching seeds only.

    The comparison is exploratory if the same runs were used to select methods.
    """
    from scipy.stats import wilcoxon
    def group(key):
        return {r["seed"]:r["loss"] for r in rows if (r["method"],r["lr"])==tuple(key)
                and np.isfinite(r["loss"]) and r["status"]!="nonfinite"}
    a,b=group(left),group(right); seeds=sorted(a.keys()&b.keys())
    if len(seeds)<2: raise ValueError("need at least two paired valid seeds")
    diffs=np.array([a[i]-b[i] for i in seeds]); rng=np.random.default_rng(seed)
    samples=rng.choice(diffs,(2000,len(diffs)),replace=True).mean(axis=1)
    return dict(n=len(seeds),mean_difference=float(diffs.mean()),
                bootstrap_95=np.quantile(samples,[.025,.975]).tolist(),
                wilcoxon_p=float(wilcoxon(diffs).pvalue) if np.any(diffs) else 1.)


def resource_snapshot():
    import os
    try:
        import psutil
        p=psutil.Process(os.getpid())
        values=dict(rss_bytes=p.memory_info().rss,cpu_percent=psutil.cpu_percent(interval=None))
    except ImportError: values=dict(rss_bytes=None,cpu_percent=None)
    try:
        import torch
        values["gpu_allocated_bytes"]=torch.cuda.memory_allocated() if torch.cuda.is_available() else None
    except ImportError: values["gpu_allocated_bytes"]=None
    return values


def export_report(rows,directory):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    clean=[{k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in r.items()} for r in rows]
    summary=summarize(rows)
    with (directory/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(clean[0]),lineterminator="\n"); w.writeheader(); w.writerows(clean)
    (directory/"report.json").write_text(json.dumps(dict(runs=clean,summary=summary),indent=2,allow_nan=False))
    with PdfPages(directory/"report.pdf") as pdf:
        fig,ax=plt.subplots(figsize=(10,5)); labels=[f'{r["method"]}\n{r["lr"]}' for r in summary if r["mean"] is not None]
        valid=[r for r in summary if r["mean"] is not None]
        ax.bar(labels,[r["mean"] for r in valid],yerr=[r["std"] for r in valid],color="#16735b",capsize=3)
        ax.set(title="Repeated-run objective (mean ± sample SD)",ylabel="Final objective"); ax.tick_params(axis="x",labelsize=7)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    return [directory/name for name in ("runs.csv","report.json","report.pdf")]
