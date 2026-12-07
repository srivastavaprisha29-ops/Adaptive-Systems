"""Joint pathway admission; development evidence never authorizes production."""
from dataclasses import dataclass
from .resource_controller import Candidate, Observation, choose

@dataclass(frozen=True)
class Pathway:
    name: str
    depth: str
    width: int
    precision: str
    payload_bytes: int
    p95_ms: float
    peak_mb: float
    quality_lower_pp: float
    joint_evidence_passed: bool

def select(observation: Observation, pathways, payload_budget: int, *, baseline="resnet18"):
    if type(payload_budget) is not int or payload_budget<0:
        raise ValueError("Invalid payload budget")
    if len({p.name for p in pathways})!=len(pathways):
        raise ValueError("Duplicate pathways")
    candidates=[]
    for p in pathways:
        if p.depth not in ("full","conditional") or p.precision not in ("fp32","int8_storage"):
            raise ValueError("Invalid pathway")
        if type(p.width) is not int or p.width<=0 or type(p.payload_bytes) is not int or p.payload_bytes<=0:
            raise ValueError("Invalid representation")
        if p.joint_evidence_passed is not True or p.payload_bytes>payload_budget:
            continue
        candidates.append(Candidate(p.name,p.p95_ms,p.peak_mb,p.quality_lower_pp))
    return choose(observation,candidates,baseline,experimental=True)
