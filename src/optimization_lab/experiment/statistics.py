"""Paired inference, multiplicity correction and explicit right-censoring."""
import itertools
import numpy as np


def paired_effect(left,right,seed=9182,minimum_pairs=5):
    """Difference left-right; exact sign-flip test for small paired samples.

    Assumes exchangeability of signs under the null. Missing/nonfinite pairs are
    excluded and counted; inferential statistics require the predeclared n floor.
    """
    keys=sorted(set(left)&set(right)); diffs=np.array([left[k]-right[k] for k in keys
                     if left[k] is not None and right[k] is not None
                     and np.isfinite(left[k]) and np.isfinite(right[k])],dtype=float)
    n=len(diffs); total=len(set(left)|set(right))
    result=dict(pairs=n,excluded=total-n,mean_difference=float(diffs.mean()) if n else None,
                median_difference=float(np.median(diffs)) if n else None,ci95=None,p_value=None,
                standardized_effect=None,inference_ready=n>=minimum_pairs)
    if n<minimum_pairs: return result
    rng=np.random.default_rng(seed)
    means=rng.choice(diffs,(10000,n),replace=True).mean(axis=1)
    std=diffs.std(ddof=1)
    obs=abs(diffs.mean())
    if n<=16:
        values=np.array([abs(np.dot(signs,diffs)/n) for signs in itertools.product((-1,1),repeat=n)])
        p=float(np.mean(values>=obs-1e-15))
    else:
        signs=rng.choice((-1,1),(20000,n)); values=np.abs(signs@diffs/n)
        p=float((1+np.sum(values>=obs-1e-15))/(len(values)+1))
    result.update(ci95=np.quantile(means,[.025,.975]).tolist(),p_value=p,
                  standardized_effect=float(diffs.mean()/std) if std>0 else None)
    return result


def holm(pvalues):
    valid=sorted((p,i) for i,p in enumerate(pvalues) if p is not None)
    out=[None]*len(pvalues); prior=0.
    for rank,(p,i) in enumerate(valid):
        prior=max(prior,min(1.,(len(valid)-rank)*p)); out[i]=prior
    return out


def target_summary(rows,wall_limit=None):
    """Reached fraction includes failures/censored runs; no artificial time imputation."""
    times=[r["target_hit"]["seconds"] for r in rows if r.get("target_hit") is not None]
    steps=[r["target_hit"]["step"] for r in rows if r.get("target_hit") is not None]
    failed=sum(r["status"] in {"error","nonfinite"} for r in rows)
    data=dict(planned=len(rows),reached=len(times),failed=failed,
              not_reached=len(rows)-len(times),median_success_seconds=float(np.median(times)) if times else None,
              median_success_steps=float(np.median(steps)) if steps else None)
    if wall_limit is not None:
        # Restricted target time: nonachievement receives the *penalty horizon* explicitly.
        # This is a conservative utility score, not an estimated actual completion time.
        penalized=[min(wall_limit,r["target_hit"]["seconds"]) if r.get("target_hit") else wall_limit for r in rows]
        data["restricted_horizon_seconds"]=wall_limit
        data["mean_horizon_penalty_seconds"]=float(np.mean(penalized))
    return data


def summarize_final(rows,metric,reference=None,wall_limit=None):
    labels=sorted({r["label"] for r in rows})
    if reference is None: reference="adamw" if "adamw" in labels else labels[0]
    if reference not in labels: raise ValueError("unknown reference")
    summaries=[]; groups={}; by_label={}
    for label in labels:
        group=[r for r in rows if r["label"]==label]
        by_label[label]=group
        groups[label]={r["seed"]:r["test"].get(metric) if r.get("test") else None for r in group}
        values=[v for v in groups[label].values() if v is not None]
        times=[r["elapsed_seconds"] for r in group if r.get("elapsed_seconds") is not None and r["status"] in {"budget","time_limit"}]
        memory=[r["resources"]["optimizer_state_bytes"] for r in group if r.get("resources")]
        summaries.append(dict(label=label,test_n=len(values),test_mean=float(np.mean(values)) if values else None,
                              test_sd=float(np.std(values,ddof=1)) if len(values)>1 else None,
                              median_run_seconds=float(np.median(times)) if times else None,
                              median_optimizer_state_bytes=float(np.median(memory)) if memory else None,
                              **target_summary(group,wall_limit)))
    comparisons=[]
    for label in labels:
        if label==reference: continue
        comparisons.append(dict(label=label,reference=reference,metric=metric,
                                **paired_effect(groups[label],groups[reference])))
    for row,adjusted in zip(comparisons,holm([r["p_value"] for r in comparisons])): row["holm_p"]=adjusted
    timing=[]
    def target_values(group,field):
        return {r["seed"]:r["target_hit"][field] if r.get("target_hit") else None for r in group}
    for label in labels:
        if label==reference: continue
        for field in ("seconds","step"):
            result=paired_effect(target_values(by_label[label],field),target_values(by_label[reference],field))
            # Survivorship restriction: descriptive secondary effects only.
            result.pop("p_value"); result.pop("inference_ready")
            timing.append(dict(label=label,reference=reference,metric="target_"+field,
                               conditioning="both_reached_target",**result))
    return dict(metric=metric,reference=reference,methods=summaries,paired=comparisons,paired_target_descriptive=timing)
