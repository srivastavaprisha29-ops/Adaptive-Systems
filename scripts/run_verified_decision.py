"""Reconstruct evidence before decision review; never authorize promotion."""
import argparse
import hashlib
import json
from pathlib import Path
from verify_reserved_evidence import verify as verify_quality
from verify_paired_latency_evidence import reconstruct
from aggregate_encoder_replays import aggregate
from research_decision import evaluate
from preflight_reserved_validation import check, RUNS

def run(args):
    if args.runs.resolve() != RUNS.resolve():
        raise ValueError('Use the canonical runs directory for checkpoint verification')
    if {p.resolve() for p in args.run} != {RUNS / 'compact-load-sweep', RUNS / 'compact-low-load'}:
        raise ValueError('Latency runs must match canonical checkpoint locks')
    fresh_preflight = check()
    if not fresh_preflight['ready_for_further_validation']:
        raise ValueError('Checkpoint preflight failed: ' + str(fresh_preflight))
    quality_integrity = verify_quality(args.runs, args.lock, args.predictions, args.quality)
    quality_bytes = args.quality.read_bytes()
    if hashlib.sha256(quality_bytes).hexdigest() != quality_integrity["quality_sha256"]:
        raise ValueError("Quality report changed after verification")
    latency = reconstruct(args.run)
    preflight_bytes = args.preflight.read_bytes()
    if json.loads(preflight_bytes) != fresh_preflight:
        raise ValueError('Supplied preflight differs from fresh verification')
    replay_bytes = args.replay.read_bytes()
    anomaly = aggregate(json.loads(replay_bytes))
    decision = evaluate(json.loads(preflight_bytes), json.loads(quality_bytes),
                        latency["latency"], anomaly)
    return dict(decision=decision, quality_integrity=quality_integrity,
                latency_evidence=latency, anomaly=anomaly,
                input_sha256={"preflight":hashlib.sha256(preflight_bytes).hexdigest(),
                              "replay":hashlib.sha256(replay_bytes).hexdigest()},
                promotion_authorized=False,
                limitations=["Replay report is supplied, not independently reconstructed.",
                             "Historical artifact consistency does not authenticate original execution.",
                             "Manual provenance and independent replication review required."])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","lock","predictions","quality","preflight","replay","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--run",type=Path,action="append",required=True)
    args=p.parse_args()
    result=run(args)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return 0 if result["decision"]["reported_gates_passed"] else 1

if __name__=="__main__":
    raise SystemExit(main())
