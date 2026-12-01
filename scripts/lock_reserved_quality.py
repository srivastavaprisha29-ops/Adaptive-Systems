"""Reserve unused CIFAR10 test IDs before frozen prediction collection."""
import argparse
import hashlib
import json
from pathlib import Path
import random

REQUIRED = ("live-pca", "load-sweep", "channel-narrow", "compact-load-sweep", "compact-low-load")


def reserve(root, size, seed=2026120104):
    excluded = set()
    sources = {}
    paths = set(root.glob("**/lock.json"))
    for name in REQUIRED:
        path = root / name / "lock.json"
        if not path.is_file():
            raise ValueError(f"Missing required evidence: {path}")
        paths.add(path)
    for path in sorted(paths):
        raw = path.read_bytes()
        lock = json.loads(raw)
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        for key in ("held_out_indices", "fresh_ids", "reserved_ids", "excluded_ids"):
            excluded.update(lock.get(key, []))
        for plan in lock.get("plans", []):
            excluded.update(row["image_id"] for row in plan.get("trace", []))
    if any(type(i) is not int or not 0 <= i < 10000 for i in excluded):
        raise ValueError("Invalid test ID in prior evidence")
    available = sorted(set(range(10000)) - excluded)
    if not 1 <= size <= len(available):
        raise ValueError(f"Requested {size}; only {len(available)} documented unused IDs")
    rng = random.Random(seed)
    selected = sorted(rng.sample(available, size))
    return dict(dataset="CIFAR10 test", seed=seed, reserved_ids=selected,
                excluded_ids=sorted(excluded), available_count=len(available),
                source_sha256=sources, family_alpha=0.05, tolerance_pp=1.0,
                limitation="Excludes documented IDs only; historical aggregate exposure and undocumented runs cannot be ruled out.",
                promotion_authorized=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = reserve(args.runs, args.size)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
