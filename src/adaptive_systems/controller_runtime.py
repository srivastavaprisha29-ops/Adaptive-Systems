"""Experimental runtime adapter; no production routing changes."""
from dataclasses import asdict
from time import perf_counter_ns
from .resource_controller import choose, Observation

def execute(observation, candidates, handlers, image, *, experimental=False,
            baseline="resnet18"):
    decision = choose(observation, candidates, baseline, experimental)
    trace = {"observation": asdict(observation), "decision": asdict(decision),
             "executed": False, "elapsed_ms": None, "deadline_met": None}
    if not decision.constraints_met:
        trace["status"] = "abstained"
        return None, trace
    if decision.action not in handlers:
        trace["status"] = "missing_handler"
        return None, trace
    start = perf_counter_ns()
    try:
        prediction = handlers[decision.action](image)
    except Exception as exc:
        trace["status"] = "inference_error"
        trace["error_type"] = type(exc).__name__
        trace["elapsed_ms"] = (perf_counter_ns()-start)/1e6
        return None, trace
    trace["elapsed_ms"] = (perf_counter_ns()-start)/1e6
    trace["executed"] = True
    trace["status"] = "complete"
    trace["deadline_met"] = trace["elapsed_ms"] <= observation.deadline_ms
    return prediction, trace
