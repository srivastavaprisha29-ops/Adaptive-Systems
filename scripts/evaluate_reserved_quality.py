"""Evaluate frozen predictions on a separately reserved, locked quality panel.

Uses simultaneous exact binomial bounds on paired discordance probabilities.
This is a quality-only gate, not a latency or deployment decision.
"""
import argparse
import hashlib
import json
from pathlib import Path
from scipy.stats import beta

REFERENCES = ("resnet18", "grid_fixed")


def evaluate(rows, reserved_ids, excluded_ids, alpha=0.05, tolerance_pp=1.0):
    if not 0 < alpha < 1 or not 0 <= tolerance_pp <= 100:
        raise ValueError("Invalid gate settings")
    ids = [r["image_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)) or len(reserved_ids) != len(set(reserved_ids)):
        raise ValueError("Empty or duplicate panel")
    if set(ids) != set(reserved_ids) or set(ids) & set(excluded_ids):
        raise ValueError("Panel mismatch or prior exposure")
    n = len(rows)
    tail = alpha / (2 * len(REFERENCES))
    result = {}
    for ref in REFERENCES:
        wins = losses = 0
        for row in rows:
            label = row["label"]
            pred = row["predictions"]
            if any(type(v) is not int or not 0 <= v < 10 for v in [label, pred["compact"], pred[ref]]):
                raise ValueError("Invalid CIFAR10 label or prediction")
            c, r = pred["compact"] == label, pred[ref] == label
            wins += int(c and not r)
            losses += int(r and not c)
        win_lower = float(beta.ppf(tail, wins, n-wins+1)) if wins else 0.0
        loss_upper = float(beta.ppf(1-tail, losses+1, n-losses)) if losses < n else 1.0
        lower = 100 * (win_lower-loss_upper)
        result[ref] = dict(wins=wins, losses=losses, ties=n-wins-losses,
                           delta_pp=100*(wins-losses)/n, simultaneous_lower_pp=lower,
                           passed=lower >= -tolerance_pp)
    return dict(panel_size=n, family_alpha=alpha, tail=tail, tolerance_pp=tolerance_pp,
                comparisons=result, quality_passed=all(v["passed"] for v in result.values()),
                quality_only=True, promotion_authorized=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    lock = json.loads(args.lock.read_text())
    rows = json.loads(args.predictions.read_text())
    report = evaluate(rows, lock["reserved_ids"], lock["excluded_ids"],
                      lock["family_alpha"], lock["tolerance_pp"])
    report["lock_sha256"] = hashlib.sha256(args.lock.read_bytes()).hexdigest()
    report["predictions_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
