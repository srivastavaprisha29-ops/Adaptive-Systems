"""Recompute paired latency evidence from original and supplemental runs."""
import argparse
import hashlib
import json
from pathlib import Path
from verify_compact_load_sweep import verify
from adaptive_systems import live_burst
from evaluate_paired_latency import evaluate
from research_decision import LEVELS

ACTIONS = ("resnet18","grid_fixed","compact")

def reconstruct(runs):
    rows, hashes, seen_images = [], {}, set()
    for run in runs:
        run = run.resolve()
        if str(run) in hashes:
            raise ValueError("Duplicate run")
        verify(run)
        lock = json.loads((run/"lock.json").read_text())
        if lock.get("diagnostic_anomaly_replay"):
            raise ValueError("Diagnostic replays cannot enter acceptance panel")
        ids = lock["fresh_ids"]
        if len(set(ids)) != len(ids) or seen_images.intersection(ids):
            raise ValueError("Repeated evaluation images")
        seen_images.update(ids)
        hashes[str(run)] = {}
        paths = [run/"lock.json",run/"summary.json",run/"sessions.json",run/"predictions.json"]
        for i, plan in enumerate(lock["plans"]):
            p95 = {}
            for action in ACTIONS:
                path = run/f"session-{i}"/f"{action}.json"
                paths.append(path)
                records = json.loads(path.read_text())
                live_burst.validate_records(plan["trace"],records)
                p95[action] = live_burst.quantile([r["response_ns"]/1e6 for r in records],.95)
            rows.append(dict(level=plan["level"],session_id=f"{run}:{i}",p95_ms=p95))
        hashes[str(run)] = {str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if {r["level"] for r in rows} != LEVELS:
        raise ValueError("Workload coverage does not match decision protocol")
    return dict(rows=rows,artifact_sha256=hashes,latency=evaluate(rows),
                promotion_authorized=False,
                limitation="Reconstructed recorded timings, not independent execution or checkpoint authentication.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=reconstruct(a.run)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
