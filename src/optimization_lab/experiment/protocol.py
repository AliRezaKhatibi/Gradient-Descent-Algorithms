"""Immutable, canonical experiment specifications and equal-budget checks."""
from dataclasses import dataclass, asdict
from pathlib import Path
from hashlib import sha256
import json
import math
import re

MAXIMIZE={"accuracy","macro_f1","balanced_accuracy","macro_precision","macro_recall"}
MINIMIZE={"loss","mae","rmse"}


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def _identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",value):
        raise ValueError("identifier must be a short alphanumeric slug")


@dataclass(frozen=True)
class Candidate:
    label: str
    trial: str
    optimizer: str
    lr: float
    kwargs: dict

    def __post_init__(self):
        for s in (self.label,self.trial,self.optimizer): _identifier(s)
        if not isinstance(self.lr,(int,float)) or not math.isfinite(self.lr) or self.lr<=0:
            raise ValueError("positive finite learning rate required")
        if not isinstance(self.kwargs,dict) or "lr" in self.kwargs:
            raise ValueError("optimizer kwargs cannot override lr")
        canonical(self.kwargs)


@dataclass(frozen=True)
class Protocol:
    name: str
    workload: str
    split_seed: int
    tuning_seeds: tuple
    evaluation_seeds: tuple
    candidates: tuple
    batch_size: int
    max_steps: int
    eval_every: int
    target_metric: str
    target: float
    device: str = "cpu"
    precision: str = "fp32"
    deterministic: bool = True
    scheduler: str = "constant"
    budget: str = "updates"
    max_seconds: float | None = None
    max_examples: int | None = None
    profile_optimizer: bool = False
    clip_norm: float | None = None
    threads: int = 1
    persist_checkpoints: bool = True
    schema: int = 1

    def __post_init__(self):
        _identifier(self.name); _identifier(self.workload)
        if self.schema!=1: raise ValueError("unsupported schema")
        if not isinstance(self.persist_checkpoints,bool): raise ValueError("persist_checkpoints must be boolean")
        if self.device not in {"cpu","cuda"} or self.precision not in {"fp32","bf16","fp16"}:
            raise ValueError("unsupported device/precision")
        if self.device=="cpu" and self.precision=="fp16":
            raise ValueError("fp16 training requires CUDA")
        if self.scheduler not in {"constant","cosine"} or self.budget not in {"updates","examples","time"}:
            raise ValueError("unsupported scheduler or budget")
        for x in (self.batch_size,self.max_steps,self.eval_every,self.threads):
            if type(x) is not int or x<1: raise ValueError("positive integer counts required")
        if self.eval_every>self.max_steps: raise ValueError("evaluation interval exceeds update cap")
        if self.budget=="time" and (self.max_seconds is None or not math.isfinite(self.max_seconds) or self.max_seconds<=0):
            raise ValueError("time budget requires max_seconds")
        if self.budget=="examples" and (type(self.max_examples) is not int or self.max_examples<self.batch_size
                                         or self.max_examples%self.batch_size or self.max_examples//self.batch_size>self.max_steps):
            raise ValueError("examples budget must be a multiple of batch size within update cap")
        if self.budget!="time" and self.max_seconds is not None or self.budget!="examples" and self.max_examples is not None:
            raise ValueError("inactive budget fields must be null")
        if self.clip_norm is not None and (not math.isfinite(self.clip_norm) or self.clip_norm<=0):
            raise ValueError("invalid gradient clip")
        if self.target_metric not in MAXIMIZE|MINIMIZE or not math.isfinite(self.target):
            raise ValueError("invalid target")
        if self.target_metric in MAXIMIZE and not 0<=self.target<=1: raise ValueError("bounded metric not in [0,1]")
        if self.target_metric in MINIMIZE and self.target<0: raise ValueError("negative loss/error target")
        for seeds in (self.tuning_seeds,self.evaluation_seeds):
            if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or not 0<=s<2**32 for s in seeds):
                raise ValueError("unique explicit integer seeds required")
        if set(self.tuning_seeds)&set(self.evaluation_seeds): raise ValueError("tuning and evaluation seeds must be disjoint")
        if type(self.split_seed) is not int or not 0<=self.split_seed<2**32: raise ValueError("invalid split seed")
        counts={}; seen=set()
        for c in self.candidates:
            if not isinstance(c,Candidate) or (c.label,c.trial) in seen: raise ValueError("duplicate or invalid candidate")
            seen.add((c.label,c.trial)); counts[c.label]=counts.get(c.label,0)+1
        if len(counts)<2 or len(set(counts.values()))!=1:
            raise ValueError("at least two methods with equal candidate counts required")

    @property
    def fingerprint(self):
        return digest(asdict(self))

    def to_dict(self):
        return asdict(self)


def load_protocol(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8"))
    raw["candidates"]=tuple(Candidate(**x) for x in raw["candidates"])
    raw["tuning_seeds"]=tuple(raw["tuning_seeds"]); raw["evaluation_seeds"]=tuple(raw["evaluation_seeds"])
    return Protocol(**raw)
