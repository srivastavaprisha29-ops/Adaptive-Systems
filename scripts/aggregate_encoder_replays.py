"""Summarize diagnostic replays without authorizing baseline promotion."""
import argparse
import json
import statistics
from pathlib import Path
from scipy.stats import beta

def interval(k, n):
    if not n:
        return None
    return [float(beta.ppf(.025, k, n-k+1)) if k else 0.,
            float(beta.ppf(.975, k+1, n-k)) if k < n else 1.]

def aggregate(report):
    runs = report["runs"]
    requested = report["repeats_requested"]
    if len(runs) > requested or len({r["index"] for r in runs}) != len(runs):
        raise ValueError("Invalid replay indices")
    actions = {}
    thresholds = None
    for run in runs:
        if run["status"] != "complete":
            continue
        audit = run["audit"]
        if thresholds is None:
            thresholds = audit["thresholds"]
        elif thresholds != audit["thresholds"]:
            raise ValueError("Inconsistent diagnostic thresholds")
        for action in ("resnet18", "grid_fixed", "compact"):
            sessions = [s for s in audit["sessions"] if s["action"] == action]
            if not sessions or any(s["missing"] or s["measured"] != s["total"] or not s["total"] for s in sessions):
                continue
            actions.setdefault(action, []).append({
                "flagged": sum(s["flagged_count"] for s in sessions),
                "measured": sum(s["measured"] for s in sessions),
                "max_flagged_gap_ms": max((f["gap_ms"] for s in sessions for f in s["flagged"]), default=None),
                "median_session_gap_ms": statistics.median(s["median_gap_ms"] for s in sessions),
            })
    summary = {}
    for action in ("resnet18", "grid_fixed", "compact"):
        records = actions.get(action, [])
        n = len(records)
        k = sum(r["flagged"] > 0 for r in records)
        summary[action] = dict(eligible_processes=n, missing_or_failed_processes=requested-n,
            processes_with_flags=k, recurrence_fraction=k/n if n else None,
            recurrence_interval_95=interval(k,n),
            measured_requests=sum(r["measured"] for r in records),
            flagged_requests=sum(r["flagged"] for r in records),
            process_records=records)
    return dict(requested=requested, recorded=len(runs), thresholds=thresholds,
                actions=summary, diagnostic_only=True, independent_hosts=False,
                promotion_authorized=False,
                limitation="Intervals assume independent process outcomes; shared host conditions may violate independence. Flags are wall/thread CPU gaps, not proven scheduler stalls.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = aggregate(json.loads(args.report.read_text()))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)

if __name__ == "__main__":
    main()
