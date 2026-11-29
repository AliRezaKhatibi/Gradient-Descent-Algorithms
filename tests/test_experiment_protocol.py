import copy
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from optimization_lab.experiment.protocol import Candidate,Protocol,load_protocol,digest
from optimization_lab.experiment.data import make_data,grouped_split,merge_groups,audit_splits,array_hash
from optimization_lab.experiment.archive import write_once,read,freeze_selection
from optimization_lab.experiment.audit import validate_manifest
from optimization_lab.experiment.statistics import paired_effect,holm,target_summary,summarize_final
from optimization_lab.experiment.training import batch_stream,hit


@pytest.fixture
def p():
    return Protocol("test","synthetic_mlp",42,(1,2),(3,4),
       (Candidate("adamw","a","adamw",.01,{}),Candidate("sgd","a","sgd",.1,{})),
       8,8,4,"accuracy",.75)


@pytest.mark.parametrize("kwargs",[
    {"tuning_seeds":(3,4)},{"evaluation_seeds":(3,3)},{"evaluation_seeds":()},
    {"name":"../bad"},{"batch_size":0},{"eval_every":9},{"target":1.1},
    {"scheduler":"bad"},{"precision":"fp16"},{"budget":"time"},{"max_seconds":1},
    {"budget":"examples","max_examples":9},{"device":"gpu"},{"clip_norm":0},
    {"split_seed":-1},{"threads":0}])
def test_protocol_rejects(p,kwargs):
    with pytest.raises(ValueError): replace(p,**kwargs)


def test_protocol_and_candidate(p,tmp_path):
    write_once(tmp_path/"p.json",p.to_dict())
    assert load_protocol(tmp_path/"p.json").fingerprint==p.fingerprint
    with pytest.raises(ValueError): replace(p,candidates=p.candidates[:1])
    with pytest.raises(ValueError): replace(p,candidates=p.candidates+(Candidate("adamw","b","adamw",.1,{}),))
    with pytest.raises(ValueError): replace(p,candidates=p.candidates+p.candidates)
    for kwargs in [{"lr":0},{"kwargs":{"lr":1}},{"optimizer":"bad/name"}]:
        with pytest.raises(ValueError): replace(p.candidates[0],**kwargs)
    assert replace(p,budget="examples",max_examples=32).max_examples==32
    assert replace(p,budget="time",max_seconds=.1).max_seconds==.1
    with pytest.raises(ValueError): write_once(tmp_path/"p.json",{"different":True})
    write_once(tmp_path/"p.json",p.to_dict())


def test_presets():
    root=Path(__file__).resolve().parents[1]/"protocols"
    files=sorted(root.glob("*.json"))
    assert len(files)>=12
    for f in files:
        if f.name!="numeric.json": assert len(load_protocol(f).candidates)>=4


def test_data_no_leakage():
    x=np.arange(60,dtype=float).reshape(30,2); x[3]=x[0]
    y=np.arange(30,dtype=float)
    groups=[str(i//2) for i in range(30)]
    d=make_data(x,y,42,"example","regression",groups,normalize=True)
    assert validate_manifest(d.manifest)["covered"]==30
    for part in d.partitions.values():
        assert (0 in part)==(3 in part)
    tr,_=d.subset("train"); np.testing.assert_allclose(tr.mean(0),0,atol=1e-6)
    assert d.manifest["normalization"]["fit_partition"]=="train"
    bad=copy.deepcopy(d.manifest); bad["partitions"]["test"].append(int(d.partitions["train"][0]))
    bad.pop("fingerprint"); bad["fingerprint"]=digest(bad)
    with pytest.raises(ValueError): validate_manifest(bad)
    with pytest.raises(ValueError): grouped_split(["a","b"],1)
    with pytest.raises(ValueError): grouped_split(["","b","c"],1)
    with pytest.raises(ValueError): merge_groups(["a"],["x","y"])
    with pytest.raises(ValueError): array_hash(np.array([object()]))


def test_official_duplicate_exclusion():
    x=np.arange(40).reshape(20,2); x[0]=x[18]
    d=make_data(x,np.arange(20,dtype=float),3,"official","regression",official_test=[18,19])
    assert d.manifest["audit"]["excluded"]==1
    assert d.partitions["test"].tolist()==[18,19]
    assert 0 not in np.concatenate([d.partitions["train"],d.partitions["validation"]])
    with pytest.raises(ValueError): make_data(x,np.arange(20),3,"official","regression",official_test=[18,18])


def test_batch_stream():
    import itertools
    a=list(itertools.islice(batch_stream(25,8,7),10)); b=list(itertools.islice(batch_stream(25,8,7),10))
    for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    assert all(len(set(x))==8 for x in a)
    assert len(set(np.concatenate(a[:3])))==24
    with pytest.raises(ValueError): next(batch_stream(3,4,1))
    assert hit("accuracy",.8,.8) and hit("loss",.2,.1) and not hit("loss",.2,None)


def test_statistics():
    a={i:float(i+1) for i in range(5)}; b={i:float(i) for i in range(5)}
    r=paired_effect(a,b)
    assert r["pairs"]==5 and r["mean_difference"]==1 and r["ci95"]==[1.,1.]
    assert r["p_value"]==.0625
    assert paired_effect({1:2.},{1:1.})["p_value"] is None
    assert paired_effect({1:None},{1:2.})["excluded"]==1
    assert paired_effect({i:i+1. for i in range(17)},{i:float(i) for i in range(17)})["p_value"]>0
    np.testing.assert_allclose(holm([.01,.04,.03])[:],[.03,.06,.06])
    assert holm([None,.1])==[None,.1]
    rows=[dict(label="adamw",seed=1,status="budget",target_hit={"step":3,"seconds":.5},test={"accuracy":.8}),
          dict(label="sgd",seed=1,status="error",test=None)]
    assert target_summary(rows,1)["mean_horizon_penalty_seconds"]==.75
    s=summarize_final(rows,"accuracy")
    assert s["methods"][1]["failed"]==1 and s["paired"][0]["pairs"]==0


def test_freeze(p,tmp_path):
    write_once(tmp_path/"dataset.json",{"fingerprint":"dataset"})
    runs=[]
    for c in p.candidates:
        for seed in p.tuning_seeds:
            runs.append(dict(label=c.label,trial=c.trial,seed=seed,phase="tuning",protocol=p.fingerprint,
                             status="budget",best_validation=.6,test=None))
    assert len(freeze_selection(tmp_path,p,runs))==2
    with pytest.raises(ValueError): freeze_selection(tmp_path,p,runs[:-1])
    runs[0]["test"]={"accuracy":.9}
    with pytest.raises(ValueError): freeze_selection(tmp_path,p,runs)
