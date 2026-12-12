"""Quality-first constrained comparator, not a reproduction of NestDNN."""
from math import isfinite
from .resource_controller import Decision

def choose_quality(observation, pathways, quality, payload_budget):
    o = observation
    fallback = Decision("none", "no feasible comparator action", None, False)
    if type(o.queue_depth) is not int or o.queue_depth < 0 or type(payload_budget) is not int or payload_budget < 0:
        return fallback
    if not all(isfinite(x) and x >= 0 for x in (o.deadline_ms,o.available_mb,o.telemetry_age_ms)) or o.telemetry_age_ms > 1000:
        return fallback
    if len({p.name for p in pathways}) != len(pathways):
        return fallback
    feasible = []
    for p in pathways:
        score = quality.get(p.name, float("nan"))
        if not all(isfinite(x) for x in (score,p.p95_ms,p.peak_mb,p.quality_lower_pp)):
            continue
        if not 0 <= score <= 100 or p.joint_evidence_passed is not True or p.quality_lower_pp < -1:
            continue
        if p.p95_ms <= 0 or p.peak_mb <= 0 or not 0 < p.payload_bytes <= payload_budget:
            continue
        latency = p.p95_ms * (o.queue_depth + 1)
        if latency <= o.deadline_ms and p.peak_mb <= o.available_mb:
            feasible.append((-score,latency,p.peak_mb,p.name))
    if not feasible:
        return fallback
    _, latency, _, name = min(feasible)
    return Decision(name,"maximum profiled quality among eligible actions",latency,True)
