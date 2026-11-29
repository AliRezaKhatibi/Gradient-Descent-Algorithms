from dataclasses import replace
import copy
import json
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from optimization_lab.experiment.protocol import Candidate,Protocol,load_protocol
from optimization_lab.experiment.workloads import get_workload
from optimization_lab.experiment.training import train_run,model_hash,state_bytes
from optimization_lab.experiment.archive import execute,read,run_path
from optimization_lab.experiment.audit import audit_archive,validate_runs
from optimization_lab.experiment.report import report,performance_profile
from optimization_lab.experiment.optimizers import build_optimizer,BASELINES,register_optimizer


@pytest.fixture
def p():
    return Protocol("smoke","synthetic_mlp",42,(11,),(101,102),
        (Candidate("sgd","a","sgd",.05,{}),Candidate("adamw","a","adamw",.01,{})),
        16,8,4,"accuracy",.6,profile_optimizer=True)


def test_train_paired(p):
    w=get_workload(p.workload,p.split_seed)
    a=train_run(p,w,p.candidates[0],11,"tuning")
    b=train_run(p,w,p.candidates[1],11,"tuning")
    assert a["initial_model_sha256"]==b["initial_model_sha256"]
    assert a["batch_stream_sha256"]==b["batch_stream_sha256"]
    assert a["test"] is None and b["test"] is None
    assert a["steps"]==8 and a["examples"]==128 and len(a["events"])==3
    assert b["resources"]["optimizer_state_bytes"]>0 and b["resources"]["optimizer_profiled_calls"]==8
    with pytest.raises(ValueError): train_run(p,w,p.candidates[0],101,"tuning")


def test_run_archive_report(p,tmp_path,monkeypatch):
    w=get_workload(p.workload,p.split_seed)
    archive=tmp_path/"archive"; output=tmp_path/"report"
    chosen=execute(archive,p,w,"tuning")
    assert not (archive/"final").exists()
    assert audit_archive(archive,False)["status"]=="TUNING_PASS"
    execute(archive,p,w,"final")
    result=audit_archive(archive)
    assert result["status"]=="PASS" and result["final"]["observed"]==4
    assert len(list((archive/"final").rglob("*.npz")))==4
    files=list((archive/"final").rglob("*.json"))
    snapshots=[x.read_bytes() for x in files]
    execute(archive,p,w,"all")
    assert snapshots==[x.read_bytes() for x in files]
    assert report(archive,output)["audit"]["status"]=="PASS"
    assert all((output/f).stat().st_size for f in ["summary.json","diagnostics.pdf","runs.csv","paired.csv"])
    profile=performance_profile([archive]); assert profile["cases"]==2
    from optimization_lab.experiment.archive import read_runs
    rows=read_runs(archive,p,"final",chosen)
    frozen=read(archive/"selection.json")["fingerprint"]
    for key,value in (("initial_model_sha256","wrong"),("best_step",999),
                      ("examples",99),("selection","wrong"),("test_checkpoint_sha256",None)):
        corrupted=copy.deepcopy(rows); corrupted[-1][key]=value
        with pytest.raises(ValueError): validate_runs(archive,p,"final",corrupted,chosen,frozen)
    corrupted=copy.deepcopy(rows); corrupted[-1]["events"].pop(1)
    with pytest.raises(ValueError,match="scheduled"): validate_runs(archive,p,"final",corrupted,chosen,frozen)
    file=files[0]; r=read(file); r["batch_stream_sha256"]="wrong"
    file.write_text(json.dumps(r))
    with pytest.raises(ValueError,match="batch order"): audit_archive(archive)


def test_final_attempt_receipt(p,tmp_path):
    w=get_workload(p.workload,p.split_seed)
    selected=execute(tmp_path,p,w,"all")
    path=run_path(tmp_path,"final",selected[0],101)
    path.unlink()  # test-only: simulate lost final evidence with receipt remaining
    with pytest.raises(ValueError,match="incomplete final attempt"):
        execute(tmp_path,p,w,"final")


@pytest.mark.parametrize("method",sorted(BASELINES-{"muon"}))
def test_baselines(method):
    model=torch.nn.Linear(3,2)
    opt=build_optimizer(method,model,.001,{})
    loss=model(torch.ones(2,3)).square().sum()
    loss.backward(); opt.step()
    assert torch.isfinite(model.weight).all()
    assert state_bytes(opt)>=0


@pytest.mark.parametrize("method",["adabelief","yogi"])
def test_adaptive_parity(method):
    from optimization_lab import Optimizer
    model=torch.nn.Linear(2,1,bias=False,dtype=torch.float64)
    with torch.no_grad(): model.weight.copy_(torch.tensor([[1.,-2.]],dtype=torch.float64))
    reference=Optimizer([1.,-2.],method,lr=.01,backend="numpy")
    opt=build_optimizer(method,model,.01,{})
    for i in range(15):
        opt.zero_grad(); model.weight.square().sum().backward(); opt.step()
        reference.step(2*reference.x)
    np.testing.assert_allclose(model.weight.detach().numpy().ravel(),reference.x,rtol=1e-10,atol=1e-10)


@pytest.mark.skipif(not hasattr(torch.optim,"Muon"),reason="official Torch Muon not available")
def test_muon():
    model=torch.nn.Linear(4,2)
    opt=build_optimizer("muon",model,.01,{"aux_lr":.001})
    model(torch.ones(2,4)).square().sum().backward(); opt.step(); opt.zero_grad()
    assert len(opt.param_groups)==2 and state_bytes(opt)>0


@pytest.mark.parametrize("name",["digits_mlp","digits_cnn","wine_mlp","sequence_transformer","synthetic_regression"])
def test_workload(p,name):
    w=get_workload(name,42)
    pp=replace(p,workload=name,max_steps=2,eval_every=1,target_metric="loss",target=1.)
    r=train_run(pp,w,pp.candidates[1],101,"final")
    assert r["status"]=="budget" and r["test"]["loss"] is not None


def test_budget_and_bf16(p):
    w=get_workload(p.workload,42)
    pp=replace(p,budget="examples",max_examples=32,precision="bf16",scheduler="cosine")
    r=train_run(pp,w,pp.candidates[1],11,"tuning")
    assert r["examples"]==32 and r["steps"]==2
    pp=replace(p,budget="time",max_seconds=.000001)
    r=train_run(pp,w,pp.candidates[1],101,"final")
    assert r["status"]=="time_limit" and r["steps"]==0 and r["target_hit"] is None
    assert r["best_validation"] is None and r["test"] is None


def test_numeric(tmp_path):
    from optimization_lab.experiment.numeric import numeric_campaign
    spec=dict(cases=[dict(name="sphere",function="sphere",dimension=8,target=.1)],
              candidates=[dict(label="gd",trial="a",optimizer="gd",lr=.1),
                          dict(label="adam",trial="a",optimizer="adam",lr=.1)],
              tuning_seeds=[1,2],evaluation_seeds=[3,4],steps=20,eval_every=5,backend="numpy")
    result=numeric_campaign(spec,tmp_path)
    assert len(result["rows"])==8
    assert all(r["gradient_evaluations"]==20 for r in result["rows"])
    with pytest.raises(ValueError): numeric_campaign(spec,tmp_path)


def test_cli_smoke(tmp_path,monkeypatch,p):
    from optimization_lab.experiment.cli import main
    from optimization_lab.experiment.archive import write_once
    import sys
    config=tmp_path/"p.json"; write_once(config,p.to_dict())
    root=tmp_path/"archive"; out=tmp_path/"report"
    for args in [
        ["run",str(config),"--output",str(root),"--phase","tuning"],
        ["audit",str(root),"--tuning-only"],
        ["run",str(config),"--output",str(root),"--phase","final"],
        ["audit",str(root)],
        ["report",str(root),"--output",str(out)],
        ["profile",str(root),"--output",str(tmp_path/"profile.json")]]:
        monkeypatch.setattr(sys,"argv",["optimization-experiment"]+args); main()
    assert (out/"paired_target_descriptive.csv").exists()
    assert (tmp_path/"profile.json").exists()


def test_metric_direction(p):
    pp=replace(p,target_metric="macro_f1",target=.6,max_steps=2,eval_every=1)
    w=get_workload(p.workload,42)
    r=train_run(pp,w,pp.candidates[1],101,"final")
    assert 0<=r["test"]["macro_f1"]<=1
    assert r["events"][0]["train_loss_mean"] is None
    assert r["events"][-1]["train_batches"]==1
