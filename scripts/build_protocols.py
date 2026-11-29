"""Generate neutral, explicit benchmark presets. Review targets before running."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"protocols"


def grid(labels):
    lr={"sgd":(.01,.05,.1),"adam":(.0003,.001,.003),"adamw":(.0003,.001,.003),
        "radam":(.0003,.001,.003),"lion":(.00003,.0001,.0003),"muon":(.005,.01,.02),
        "adabelief":(.0003,.001,.003),"yogi":(.0003,.001,.003)}
    result=[]
    for label in labels:
        for idx,rate in enumerate(lr[label]):
            for j,wd in enumerate((0.,.01)):
                kwargs={"weight_decay":wd}
                if label=="sgd": kwargs["momentum"]=.9
                if label=="muon": kwargs["aux_lr"]=.001
                result.append(dict(label=label,trial=f"lr{idx}-wd{j}",optimizer=label,lr=rate,kwargs=kwargs))
    return result


def preset(name,workload,metric,target,device,steps,batch,interval,labels=None):
    return dict(name=name,workload=workload,split_seed=42,tuning_seeds=[11,22,33],
                evaluation_seeds=list(range(101,111)),candidates=grid(labels or ["sgd","adam","adamw","radam","lion","adabelief","yogi"]),
                batch_size=batch,max_steps=steps,eval_every=interval,target_metric=metric,target=target,
                device=device,precision="fp32",deterministic=True,scheduler="cosine",
                budget="updates",max_seconds=None,max_examples=None,profile_optimizer=False,clip_norm=None,threads=2)


def main():
    ROOT.mkdir(exist_ok=True)
    smoke=preset("cpu_smoke","synthetic_mlp","accuracy",.6,"cpu",12,16,4)
    smoke["tuning_seeds"]=[11]; smoke["evaluation_seeds"]=[101,102]
    smoke["candidates"]=[dict(label=l,trial=f"lr{i}",optimizer=l,lr=rate,kwargs={"weight_decay":0.})
                         for l,rates in (("sgd",(.03,.1)),("adamw",(.003,.01))) for i,rate in enumerate(rates)]
    smoke["scheduler"]="constant"; smoke["threads"]=1
    specs=[smoke,
        preset("digits_mlp","digits_mlp","accuracy",.9,"cpu",500,64,25),
        preset("digits_cnn","digits_cnn","accuracy",.93,"cpu",500,64,25),
        preset("wine_mlp","wine_mlp","accuracy",.9,"cpu",300,16,20),
        preset("synthetic_regression","synthetic_regression","loss",.05,"cpu",400,32,20),
        preset("sequence_transformer","sequence_transformer","accuracy",.6,"cpu",500,32,25),
        preset("mnist","mnist_cnn","accuracy",.97,"cuda",4000,128,200),
        preset("fashion_mnist","fashion_mnist_cnn","accuracy",.85,"cuda",4000,128,200),
        preset("cifar10","cifar10_resnet18","accuracy",.75,"cuda",10000,128,500),
        preset("cifar100","cifar100_resnet18","accuracy",.35,"cuda",15000,128,500),
        preset("digits_muon","digits_mlp","accuracy",.9,"cpu",500,64,25,["adamw","muon"])]
    time=preset("digits_time_budget","digits_mlp","accuracy",.9,"cpu",10000,64,25)
    time.update(budget="time",max_seconds=10.)
    specs.append(time)
    samples=preset("digits_examples_budget","digits_mlp","accuracy",.9,"cpu",500,64,25)
    samples.update(budget="examples",max_examples=64*500)
    specs.append(samples)
    for spec in specs:
        (ROOT/(spec["name"]+".json")).write_text(json.dumps(spec,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__": main()
