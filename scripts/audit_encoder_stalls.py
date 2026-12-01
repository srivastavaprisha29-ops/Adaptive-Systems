"""Diagnose encoder wall/thread CPU gaps in existing compact sweep records."""
import argparse
import json
import math
import statistics
from pathlib import Path


def audit_rows(rows, min_gap_ms=5.0, min_gap_fraction=0.5):
    if not math.isfinite(min_gap_ms) or min_gap_ms < 0:
        raise ValueError("Invalid gap threshold")
    if not 0 <= min_gap_fraction <= 1:
        raise ValueError("Invalid fraction threshold")
    samples, flagged = [], []
    missing = 0
    for row in rows:
        stages = row["stages"]
        if "encoder_thread_cpu_ns" not in stages:
            missing += 1
            continue
        wall, cpu = stages["encoder_ns"], stages["encoder_thread_cpu_ns"]
        if not all(isinstance(v, int) and v >= 0 for v in (wall, cpu)):
            raise ValueError("Invalid encoder timing")
        gap = max(0, wall - cpu)
        fraction = gap / wall if wall else 0.0
        sample = dict(image_id=row["image_id"], wall_ms=wall / 1e6,
                      thread_cpu_ms=cpu / 1e6, gap_ms=gap / 1e6,
                      gap_fraction=fraction)
        samples.append(sample)
        if gap > 0 and sample["gap_ms"] >= min_gap_ms and fraction >= min_gap_fraction:
            flagged.append(sample)
    return dict(total=len(rows), measured=len(samples), missing=missing,
                flagged_count=len(flagged), flagged=sorted(flagged, key=lambda r: -r["gap_ms"]),
                median_gap_ms=statistics.median(r["gap_ms"] for r in samples) if samples else None)


def audit_run(run, min_gap_ms=5.0, min_gap_fraction=0.5):
    lock = json.loads((run / "lock.json").read_text())
    results = []
    for index, plan in enumerate(lock["plans"]):
        for action in lock["actions"]:
            rows = json.loads((run / f"session-{index}" / f"{action}.json").read_text())
            if [r["image_id"] for r in rows] != [r["image_id"] for r in plan["trace"]]:
                raise ValueError("Trace mismatch")
            results.append(dict(session=index, level=plan["level"], action=action,
                                **audit_rows(rows, min_gap_ms, min_gap_fraction)))
    return dict(thresholds=dict(min_gap_ms=min_gap_ms, min_gap_fraction=min_gap_fraction),
                diagnostic_only=True, sessions=results,
                limitation="Wall minus calling-thread CPU is a proxy, not proof of scheduler stalls; other threads and timing boundaries can contribute.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--min-gap-ms", type=float, default=5.0)
    parser.add_argument("--min-gap-fraction", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(audit_run(args.run, args.min_gap_ms, args.min_gap_fraction), indent=2))
