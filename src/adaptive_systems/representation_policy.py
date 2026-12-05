"""Historical eligibility is diagnostic only, not production authorization."""
from math import isfinite
from .width_precision import ACTIONS

def select(report, latency, payload_budget, remaining_ms):
    if report.get("parity_passed") is not True or report.get("promotion_authorized") is not False:
        raise ValueError("Expected diagnostic parity report")
    if not all(isfinite(v) and v>=0 for v in (payload_budget,remaining_ms)):
        raise ValueError("Invalid budget")
    eligible=[]
    for name in ACTIONS:
        q=report["quality"][name]
        ms=latency[name]
        size=q["payload_bytes"]
        lower=q["lower_pp"]
        if not all(isfinite(v) for v in (ms,size,lower)) or ms<=0 or size<=0:
            raise ValueError("Invalid profile")
        if q["historical_gate_passed"] is True and lower>=-1 and size<=payload_budget and ms<=remaining_ms:
            eligible.append((size,ms,name))
    return min(eligible)[2] if eligible else None
