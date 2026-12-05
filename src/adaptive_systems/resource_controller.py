"""Experimental routing only; no baseline promotion or calibrated guarantees."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Candidate:
    name: str
    p95_ms: float
    peak_mb: float
    quality_lower_pp: float

@dataclass(frozen=True)
class Observation:
    queue_depth: int
    deadline_ms: float
    available_mb: float
    telemetry_age_ms: float

@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    predicted_ms: float | None
    constraints_met: bool

def choose(observation: Observation, candidates: list[Candidate],
           baseline: str = "resnet18", experimental: bool = False) -> Decision:
    """Conservative queue proxy; estimates are not measured deadline guarantees."""
    o = observation
    fallback = Decision(baseline, "fallback: no eligible safe action", None, False)
    if (type(o.queue_depth) is not int or o.queue_depth < 0 or
        not all(isfinite(x) and x >= 0 for x in
                (o.deadline_ms, o.available_mb, o.telemetry_age_ms)) or
        o.telemetry_age_ms > 1000):
        return Decision(baseline, "fallback: invalid or stale telemetry", None, False)
    if len({c.name for c in candidates}) != len(candidates):
        return fallback
    eligible = []
    for c in candidates:
        if c.name != baseline and not experimental:
            continue
        if not all(isfinite(x) for x in (c.p95_ms, c.peak_mb, c.quality_lower_pp)):
            continue
        if c.p95_ms <= 0 or c.peak_mb <= 0 or c.quality_lower_pp < -1:
            continue
        predicted = c.p95_ms * (o.queue_depth + 1)
        if predicted <= o.deadline_ms and c.peak_mb <= o.available_mb:
            eligible.append((predicted, c.peak_mb, c.name))
    if not eligible:
        return fallback
    predicted, _, name = min(eligible)
    return Decision(name, "eligible minimum estimated latency", predicted, True)
