"""Reproducible tables, diagnostic curves and PDF from audited archives."""
from pathlib import Path
import csv
import json
import numpy as np
from .archive import read,read_runs
from .audit import audit_archive
from .protocol import load_protocol,Candidate
from .statistics import summarize_final


def _csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); w.writeheader(); w.writerows(rows)


def report(root,out,reference=None):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if root.resolve()==out.resolve(): raise ValueError("use a separate report directory")
    audit=audit_archive(root)
    p=load_protocol(root/"protocol.json"); selection=read(root/"selection.json")
    selected=[Candidate(**c) for c in selection["candidates"]]
    final=read_runs(root,p,"final",selected)
    summary=summarize_final(final,p.target_metric,reference,p.max_seconds if p.budget=="time" else None)
    payload=dict(audit=audit,summary=summary,protocol=p.to_dict(),selection=selection)
    (out/"summary.json").write_text(json.dumps(payload,allow_nan=False,indent=2),encoding="utf-8")
    _csv(out/"summary.csv",summary["methods"])
    _csv(out/"paired.csv",summary["paired"])
    _csv(out/"paired_target_descriptive.csv",summary["paired_target_descriptive"])
    flat_runs=[]; trajectories=[]
    for r in final:
        row={k:r.get(k) for k in ("label","trial","optimizer","seed","status","steps","examples","elapsed_seconds","best_validation","best_step")}
        row.update({"target_"+k:r["target_hit"][k] if r.get("target_hit") else None for k in ("seconds","step","examples")})
        row.update({"test_"+k:v for k,v in (r.get("test") or {}).items()})
        row.update(r.get("resources") or {})
        flat_runs.append(row)
        for e in r["events"]:
            trajectories.append(dict(label=r["label"],seed=r["seed"],step=e["step"],examples=e["examples"],seconds=e["seconds"],
                                     train_loss_mean=e["train_loss_mean"],train_batches=e["train_batches"],**e["validation"]))
    _csv(out/"runs.csv",flat_runs); _csv(out/"trajectories.csv",trajectories)
    with PdfPages(out/"diagnostics.pdf") as pdf:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for label in sorted({r["label"] for r in final}):
            group=[r for r in final if r["label"]==label]
            for i,r in enumerate(group):
                if not r["events"]: continue
                vals=[e["validation"][p.target_metric] for e in r["events"]]
                vals=[np.nan if v is None else v for v in vals]
                for ax,key in zip(axes,("step","seconds")):
                    ax.plot([e[key] for e in r["events"]],vals,alpha=.6,label=label if i==0 else None)
        for ax,title in zip(axes,("Updates","Wall time (seconds)")):
            ax.axhline(p.target,ls="--",color="black",alpha=.5); ax.set(xlabel=title,ylabel="Validation "+p.target_metric); ax.legend()
        fig.savefig(out/"convergence.png",dpi=150); pdf.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        labels=[m["label"] for m in summary["methods"]]
        axes[0].bar(labels,[m["reached"]/m["planned"] for m in summary["methods"]]); axes[0].set(title="Target reached (all planned runs)",ylim=(0,1))
        for i,label in enumerate(labels):
            vals=[r["test"][p.target_metric] for r in final if r["label"]==label and r.get("test") and r["test"].get(p.target_metric) is not None]
            axes[1].scatter([i]*len(vals),vals)
        axes[1].set(xticks=range(len(labels)),xticklabels=labels,title="Held-out metric per seed",ylabel=p.target_metric)
        fig.savefig(out/"outcomes.png",dpi=150); pdf.savefig(fig); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        for label in labels:
            group=[r for r in final if r["label"]==label]
            times=sorted(r["target_hit"]["seconds"] for r in group if r.get("target_hit"))
            if times: ax.step([0]+times,[0]+list(np.arange(1,len(times)+1)/len(group)),where="post",label=label)
            else: ax.plot([0,max([r.get("elapsed_seconds",0) for r in group])],[0,0],label=label)
        ax.set(xlabel="Observed seconds",ylabel="Fraction of all planned runs reaching target",ylim=(0,1.05))
        ax.legend(); pdf.savefig(fig); fig.savefig(out/"target_fraction.png",dpi=150); plt.close(fig)
    bullets=["# Experimental report","",f"Protocol: {p.fingerprint}",f"Dataset: {audit['dataset']}",
             f"Budget: {p.budget}; target: {p.target_metric} {p.target}","",
             "This report summarizes recorded runs; it is not a claim of universal superiority.",
             "Tuning used validation only; the held-out test was evaluated from the selected validation checkpoint.",
             "Timing includes validation and checkpoint copies but excludes initial model construction and final test.",
             "Target time is observed at the first scheduled validation that crosses the fixed threshold; unreached runs are retained.",
             "A successful-only median is descriptive; it must be read with the reach fraction.",
             "Paired inference is suppressed for fewer than five complete seed pairs; intervals are unadjusted, p-values Holm-adjusted.",
             "", "| Method | Test n | Mean | SD | Reached / planned |",
             "|---|---:|---:|---:|---:|"]
    for m in summary["methods"]:
        bullets.append(f"| {m['label']} | {m['test_n']} | {m['test_mean']} | {m['test_sd']} | {m['reached']}/{m['planned']} |")
    (out/"REPORT.md").write_text("\n".join(bullets)+"\n",encoding="utf-8")
    return payload


def performance_profile(roots,ratios=(1,1.25,1.5,2,3,5,10)):
    """Dolan-More-style empirical profiles over paired workload/seed instances."""
    cases=[]; labels=None; signatures=[]
    for root in roots:
        root=Path(root); audit_archive(root)
        p=load_protocol(root/"protocol.json")
        selected=[Candidate(**c) for c in read(root/"selection.json")["candidates"]]
        final=read_runs(root,p,"final",selected)
        method_set={c.label for c in selected}
        if labels is None: labels=method_set
        elif labels!=method_set: raise ValueError("profile requires common method labels")
        env=read(root/"environment.json")
        signature=(env["platform"],env["machine"],env["cpu"],env["gpu"],p.device,p.precision,p.threads,p.deterministic,
                   p.profile_optimizer,env["packages"],env["source_sha256"])
        if signatures and signature!=signatures[0]: raise ValueError("profile requires matching hardware/software and timing mode")
        signatures.append(signature)
        for seed in p.evaluation_seeds:
            row={r["label"]:r["target_hit"]["seconds"] if r.get("target_hit") else np.inf for r in final if r["seed"]==seed}
            cases.append(row)
    if not cases: raise ValueError("no benchmark cases")
    profiles={}
    for label in sorted(labels):
        relative=[]
        for row in cases:
            best=min(row.values())
            relative.append(row[label]/max(best,1e-12) if np.isfinite(row[label]) and np.isfinite(best) else np.inf)
        profiles[label]=[float(np.mean(np.array(relative)<=r)) for r in ratios]
    return dict(cases=len(cases),all_failed=sum(not any(np.isfinite(v) for v in c.values()) for c in cases),ratios=list(ratios),profiles=profiles)
