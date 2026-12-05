"""Host memory telemetry, not a hard process or cgroup memory limit."""
from dataclasses import dataclass
from time import monotonic_ns
from .resource_controller import Observation

@dataclass(frozen=True)
class Snapshot:
    available_mb: float
    captured_ns: int

def capture():
    import psutil
    return Snapshot(psutil.virtual_memory().available/1e6,monotonic_ns())

def observation(snapshot,queue_depth,deadline_ms):
    age=(monotonic_ns()-snapshot.captured_ns)/1e6
    return Observation(queue_depth,deadline_ms,snapshot.available_mb,age)
