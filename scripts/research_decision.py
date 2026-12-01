"""Summarize evidence for manual review; never authorize promotion."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REFS = {"resnet18", "grid_fixed"}
LEVELS = {"reference_below", "reference_near", "reference_above",
          "compact_near", "compact_above", "verified_low"}

def finite_at_least(value, minimum):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum

def evaluate(preflight, quality, latency, anomaly):
    q = quality.get("comparisons", {})
    rows = latency.get("comparisons", [])
    pairs = [(r.get("level"), r.get("reference")) for r in rows]
    expected = {(level, ref) for level in LEVELS for ref in REFS}
    a = anomaly.get("actions", {})
    requested = anomaly.get("requested", 0)
    gates = {
        "artifact_preflight_reported_ready": preflight.get("ready_for_further_validation") is True
            and not preflight.get("missing") and not preflight.get("errors")
            and set(preflight.get("verified_checkpoints", {})) == {"compact", "heads", "encoder"},
        "reserved_quality": set(q) == REFS and quality.get("family_alpha") == .05
            and quality.get("tolerance_pp") == 1 and quality.get("quality_passed") is True
            and all(v.get("passed") is True and finite_at_least(v.get("simultaneous_lower_pp"), -1)
                    for v in q.values()),
        "complete_workload_coverage": len(pairs) == len(expected) and set(pairs) == expected,
        "latency": bool(rows) and all(r.get("latency_gate_passed") is True
            and finite_at_least(r.get("lower_bound_pct"), 5)
            and finite_at_least(r.get("sessions"), 6)
            and type(r.get("tail_alpha")) in (int,float)
            and 0 < r["tail_alpha"] <= .05/len(expected) for r in rows),
        "diagnostic_replay_coverage": type(requested) is int and requested >= 6
            and set(a) == REFS | {"compact"}
            and all(v.get("eligible_processes") == requested
                    and v.get("missing_or_failed_processes") == 0 for v in a.values()),
    }
    return dict(gates=gates, failed=[k for k,v in gates.items() if not v],
                reported_gates_passed=all(gates.values()),
                anomaly_summary=a, promotion_authorized=False,
                manual_review_required=True,
                limitations=["Input reports are not independently authenticated.",
                             "Trace provenance, workload realization and independent host replication require review.",
                             "Anomaly flags require interpretation; no recurrence threshold is established.",
                             "Separate confidence families do not imply a joint 95% guarantee."])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("preflight", "quality", "latency", "anomaly", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    raw = {name: getattr(args,name).read_bytes() for name in
           ("preflight","quality","latency","anomaly")}
    report = evaluate(**{k:json.loads(v) for k,v in raw.items()})
    report["input_sha256"] = {k:hashlib.sha256(v).hexdigest() for k,v in raw.items()}
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return 0 if report["reported_gates_passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
