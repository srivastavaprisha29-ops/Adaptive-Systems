"""Diagnostic cascade. Logit margins are not calibrated probabilities."""
from math import isfinite
from time import perf_counter_ns

def cascade(features, classify, actions, quality, profiles, thresholds, budget, deadline_ms):
    if not all(isfinite(x) and x>=0 for x in (budget,deadline_ms)):
        raise ValueError("Invalid budget")
    start=perf_counter_ns()
    used=0
    attempts=[]
    for action in actions:
        q=quality[action]
        size=q["payload_bytes"]
        cost=profiles[action]
        threshold=thresholds[action]
        if not all(isfinite(x) for x in (size,cost,threshold,q["lower_pp"])) or size<=0 or cost<=0 or threshold<0:
            raise ValueError("Invalid action profile")
        if q["historical_gate_passed"] is not True or q["lower_pp"] < -1:
            continue
        if used+size>budget or (perf_counter_ns()-start)/1e6+cost>deadline_ms:
            continue
        result=classify(features,action)
        actual=result.payload_bytes+result.scale_bytes
        if actual!=size: raise ValueError("Payload profile mismatch")
        used+=actual
        elapsed=(perf_counter_ns()-start)/1e6
        attempts.append(dict(action=action,margin=result.margin,payload_bytes=actual,elapsed_ms=elapsed))
        if elapsed<=deadline_ms and isfinite(result.margin) and result.margin>=threshold:
            return dict(prediction=result.prediction,attempts=attempts,payload_bytes=used,elapsed_ms=elapsed,status="complete")
    return dict(prediction=None,attempts=attempts,payload_bytes=used,elapsed_ms=(perf_counter_ns()-start)/1e6,status="abstained")
