"""Evaluate matched session p95 reductions; diagnostic, never automatic promotion."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

REFERENCES = ("resnet18", "grid_fixed")

def evaluate(rows, seed=20261201, draws=20000):
    if draws < 10000:
        raise ValueError("At least 10000 bootstrap draws required")
    groups = {}
    seen = set()
    for row in rows:
        key = (row["level"], row["session_id"])
        if key in seen:
            raise ValueError("Duplicate matched session")
        seen.add(key)
        p95 = row["p95_ms"]
        if any(not isinstance(p95[a], (int,float)) or not math.isfinite(p95[a]) or p95[a] <= 0
               for a in (*REFERENCES, "compact")):
            raise ValueError("Invalid p95")
        groups.setdefault(row["level"], []).append(p95)
    if not groups:
        raise ValueError("No matched sessions")
    rng = np.random.default_rng(seed)
    alpha = .05 / (len(groups)*len(REFERENCES))
    comparisons = []
    for level, sessions in sorted(groups.items()):
        n = len(sessions)
        indices = rng.integers(0,n,size=(draws,n))
        for ref in REFERENCES:
            gains = np.array([100*(1-s["compact"]/s[ref]) for s in sessions])
            lower = float(np.quantile(gains[indices].mean(axis=1), alpha))
            comparisons.append(dict(level=level, reference=ref, sessions=n,
                mean_paired_reduction_pct=float(gains.mean()),
                session_sd_pct=float(gains.std(ddof=1)) if n>1 else None,
                lower_bound_pct=lower, tail_alpha=alpha,
                latency_gate_passed=bool(n>=6 and lower>=5)))
    return dict(comparisons=comparisons, seed=seed, bootstrap_draws=draws,
                all_supplied_latency_gates_passed=all(c["latency_gate_passed"] for c in comparisons),
                promotion_authorized=False, diagnostic_only=True,
                limitation="Caller must establish matched trace provenance, complete prespecified workload coverage and independent session clusters. Bootstrap bounds with few clusters are approximate.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=evaluate(json.loads(args.input.read_text()))
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
